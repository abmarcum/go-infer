package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

var semverRe = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+([-.][A-Za-z0-9.]+)?$`)

func main() {
	var outDir string
	var pkgVersion string

	defaultVer := "1.0.0"
	if data, err := os.ReadFile("VERSION"); err == nil {
		defaultVer = strings.TrimSpace(string(data))
	}

	flag.StringVar(&outDir, "out", "bin/dist", "Output directory for packages")
	flag.StringVar(&pkgVersion, "version", defaultVer, "Version of package")
	flag.Parse()

	// Strip leading 'v' if tag formatted like v1.0.0 and strictly validate semver to prevent injection
	pkgVersion = strings.TrimPrefix(strings.TrimSpace(pkgVersion), "v")
	if !semverRe.MatchString(pkgVersion) {
		log.Fatalf("Invalid package version %q: must match semantic version format (e.g. 1.0.0)", pkgVersion)
	}

	if err := os.MkdirAll(outDir, 0755); err != nil {
		log.Fatalf("Failed to create out dir: %v", err)
	}

	architectures := []struct {
		debArch string
		rpmArch string
	}{
		{"amd64", "x86_64"},
		{"arm64", "aarch64"},
	}

	for _, arch := range architectures {
		fmt.Printf(">>> Building GoInfer for Linux %s...\n", arch.debArch)
		binName := fmt.Sprintf("goinfer-linux-%s", arch.debArch)
		binPath := filepath.Join(outDir, binName)

		cmd := exec.Command("go", "build", "-trimpath", "-ldflags=-s -w -X main.Version="+pkgVersion, "-o", binPath, ".")
		cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS=linux", "GOARCH="+arch.debArch)
		if out, err := cmd.CombinedOutput(); err != nil {
			log.Fatalf("Go build failed for %s: %v\nOutput: %s", arch.debArch, err, string(out))
		}

		binData, err := os.ReadFile(binPath)
		if err != nil {
			log.Fatalf("Failed to read binary: %v", err)
		}

		// 1. Build Debian Package (.deb)
		fmt.Printf(">>> Packaging Debian/Ubuntu (.deb) for %s...\n", arch.debArch)
		debPath := filepath.Join(outDir, fmt.Sprintf("goinfer_%s_%s.deb", pkgVersion, arch.debArch))
		if err := buildDeb(debPath, arch.debArch, pkgVersion, binData); err != nil {
			log.Fatalf("Failed to build deb for %s: %v", arch.debArch, err)
		}
		fmt.Printf("    Created: %s\n", debPath)

		// 2. Build RPM Spec
		fmt.Printf(">>> Packaging RedHat/CentOS/Fedora (.rpm) for %s...\n", arch.rpmArch)
		rpmPath := filepath.Join(outDir, fmt.Sprintf("goinfer-%s-1.%s.rpm", pkgVersion, arch.rpmArch))
		if err := buildRPM(rpmPath, arch.rpmArch, pkgVersion, binPath); err != nil {
			fmt.Printf("    Note: %v\n", err)
		} else {
			fmt.Printf("    Created: %s\n", rpmPath)
		}
	}

	fmt.Println("\n=================================================================")
	fmt.Printf("Package generation complete! Files available in: %s\n", outDir)
	fmt.Println("=================================================================")
}

func buildDeb(debPath, arch, version string, binData []byte) error {
	serviceContent, err := os.ReadFile("packaging/systemd/goinfer.service")
	if err != nil {
		return fmt.Errorf("read service file: %w", err)
	}
	confContent, err := os.ReadFile("packaging/default/goinfer.conf")
	if err != nil {
		return fmt.Errorf("read conf file: %w", err)
	}
	controlTemplate, err := os.ReadFile("packaging/debian/control")
	if err != nil {
		return fmt.Errorf("read control template: %w", err)
	}
	postinst, err := os.ReadFile("packaging/debian/postinst")
	if err != nil {
		return fmt.Errorf("read postinst: %w", err)
	}
	prerm, err := os.ReadFile("packaging/debian/prerm")
	if err != nil {
		return fmt.Errorf("read prerm: %w", err)
	}
	postrm, err := os.ReadFile("packaging/debian/postrm")
	if err != nil {
		return fmt.Errorf("read postrm: %w", err)
	}

	controlContent := strings.ReplaceAll(string(controlTemplate), "ARCH_PLACEHOLDER", arch)
	controlContent = strings.ReplaceAll(controlContent, "VERSION_PLACEHOLDER", version)
	controlContent = strings.ReplaceAll(controlContent, "Version: 1.0.0", "Version: "+version)

	// Create control.tar.gz
	var controlBuf bytes.Buffer
	gw := gzip.NewWriter(&controlBuf)
	tw := tar.NewWriter(gw)

	for _, f := range []struct {
		name string
		data []byte
		mode int64
	}{
		{"control", []byte(controlContent), 0644},
		{"postinst", postinst, 0755},
		{"prerm", prerm, 0755},
		{"postrm", postrm, 0755},
	} {
		if err := addTarFile(tw, f.name, f.data, f.mode); err != nil {
			return err
		}
	}
	if err := tw.Close(); err != nil {
		return err
	}
	if err := gw.Close(); err != nil {
		return err
	}

	// Create data.tar.gz
	var dataBuf bytes.Buffer
	gwData := gzip.NewWriter(&dataBuf)
	twData := tar.NewWriter(gwData)

	for _, d := range []string{
		"usr/", "usr/bin/",
		"lib/", "lib/systemd/", "lib/systemd/system/",
		"etc/", "etc/goinfer/",
		"var/", "var/lib/", "var/lib/goinfer/", "var/lib/goinfer/models/",
		"var/log/", "var/log/goinfer/",
	} {
		if err := addTarDir(twData, d); err != nil {
			return err
		}
	}
	if err := addTarFile(twData, "usr/bin/goinfer", binData, 0755); err != nil {
		return err
	}
	if err := addTarFile(twData, "lib/systemd/system/goinfer.service", serviceContent, 0644); err != nil {
		return err
	}
	if err := addTarFile(twData, "etc/goinfer/goinfer.conf", confContent, 0644); err != nil {
		return err
	}

	if err := twData.Close(); err != nil {
		return err
	}
	if err := gwData.Close(); err != nil {
		return err
	}

	// Write Ar archive (.deb)
	outFile, err := os.Create(debPath)
	if err != nil {
		return err
	}
	defer outFile.Close()

	// Ar magic
	if _, err := outFile.WriteString("!<arch>\n"); err != nil {
		return err
	}

	if err := writeArMember(outFile, "debian-binary", []byte("2.0\n"), 0644); err != nil {
		return err
	}
	if err := writeArMember(outFile, "control.tar.gz", controlBuf.Bytes(), 0644); err != nil {
		return err
	}
	if err := writeArMember(outFile, "data.tar.gz", dataBuf.Bytes(), 0644); err != nil {
		return err
	}

	return outFile.Close()
}

func addTarFile(tw *tar.Writer, name string, data []byte, mode int64) error {
	hdr := &tar.Header{
		Name:     name,
		Mode:     mode,
		Size:     int64(len(data)),
		ModTime:  time.Now(),
		Typeflag: tar.TypeReg,
		Uname:    "root",
		Gname:    "root",
	}
	if err := tw.WriteHeader(hdr); err != nil {
		return err
	}
	_, err := tw.Write(data)
	return err
}

func addTarDir(tw *tar.Writer, name string) error {
	hdr := &tar.Header{
		Name:     name,
		Mode:     0755,
		ModTime:  time.Now(),
		Typeflag: tar.TypeDir,
		Uname:    "root",
		Gname:    "root",
	}
	return tw.WriteHeader(hdr)
}

func writeArMember(w io.Writer, name string, data []byte, mode int64) error {
	nameField := fmt.Sprintf("%-16s", name)
	mtimeField := fmt.Sprintf("%-12d", time.Now().Unix())
	uidField := fmt.Sprintf("%-6d", 0)
	gidField := fmt.Sprintf("%-6d", 0)
	modeField := fmt.Sprintf("%-8o", mode)
	sizeField := fmt.Sprintf("%-10d", len(data))
	trailer := "`\n"

	header := nameField + mtimeField + uidField + gidField + modeField + sizeField + trailer
	if _, err := w.Write([]byte(header)); err != nil {
		return err
	}
	if _, err := w.Write(data); err != nil {
		return err
	}
	if len(data)%2 != 0 {
		if _, err := w.Write([]byte("\n")); err != nil {
			return err
		}
	}
	return nil
}

func buildRPM(rpmPath, arch, version, binPath string) error {
	if _, err := exec.LookPath("rpmbuild"); err != nil {
		return fmt.Errorf("rpmbuild not found on host. Spec file available at packaging/rpm/goinfer.spec")
	}

	topDir, err := os.MkdirTemp("", "rpmbuild-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(topDir)

	for _, d := range []string{"BUILD", "RPMS", "SOURCES", "SPECS", "SRPMS"} {
		if err := os.MkdirAll(filepath.Join(topDir, d), 0755); err != nil {
			return err
		}
	}

	if err := copyFile(binPath, filepath.Join(topDir, "SOURCES", "goinfer")); err != nil {
		return err
	}
	if err := copyFile("packaging/systemd/goinfer.service", filepath.Join(topDir, "SOURCES", "goinfer.service")); err != nil {
		return err
	}
	if err := copyFile("packaging/default/goinfer.conf", filepath.Join(topDir, "SOURCES", "goinfer.conf")); err != nil {
		return err
	}

	cmd := exec.Command("rpmbuild", "--define", "_topdir "+topDir, "--define", "version "+version, "--target", arch, "-bb", "packaging/rpm/goinfer.spec")
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("rpmbuild error: %v, output: %s", err, string(out))
	}

	matches, _ := filepath.Glob(filepath.Join(topDir, "RPMS", arch, "*.rpm"))
	if len(matches) > 0 {
		return copyFile(matches[0], rpmPath)
	}
	return fmt.Errorf("no rpm produced")
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()

	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()

	_, err = io.Copy(out, in)
	return err
}
