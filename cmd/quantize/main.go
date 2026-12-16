package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"flag"
	"fmt"
	"go-inference/pkg/gguf"
	"go-inference/pkg/quant"
	"log"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

func main() {
	var (
		inputPath  string
		outputPath string
		targetType string
	)

	flag.StringVar(&inputPath, "input", "", "Path to input GGUF model file")
	flag.StringVar(&outputPath, "output", "", "Path to output quantized GGUF model file")
	flag.StringVar(&targetType, "type", "q4_0", "Target quantization format: q4_0, q8_0")
	flag.Parse()

	if inputPath == "" || outputPath == "" {
		fmt.Fprintf(os.Stderr, "GGUF Quantization Tool - Pure Go\n\n")
		fmt.Fprintf(os.Stderr, "Usage: quantize -input <model.gguf> -output <model-q4_0.gguf> [-type q4_0|q8_0]\n\n")
		flag.PrintDefaults()
		os.Exit(1)
	}

	start := time.Now()
	log.Printf("Opening input model: %s", inputPath)
	reader, err := gguf.OpenFile(inputPath)
	if err != nil {
		log.Fatalf("Failed to open GGUF file: %v", err)
	}
	defer reader.Close()

	log.Printf("Model contains %d tensors. Target quantization: %s", len(reader.Header.Tensors), targetType)

	var targetGGMLType uint32
	switch strings.ToLower(targetType) {
	case "q8_0":
		targetGGMLType = gguf.GGMLTypeQ8_0
	case "q4_0":
		targetGGMLType = gguf.GGMLTypeQ4_0
	default:
		log.Fatalf("Unsupported target type: %s (choose q4_0 or q8_0)", targetType)
	}

	// Pass 1: Deterministic tensor ordering & header layout calculation (zero tensor data buffered in RAM)
	names := make([]string, 0, len(reader.Header.Tensors))
	for name := range reader.Header.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)

	type tensorPlan struct {
		name           string
		info           gguf.TensorInfo
		shouldQuantize bool
		newType        uint32
		alignedOffset  uint64
		prePad         uint64
		outBytes       uint64
	}

	plans := make([]tensorPlan, 0, len(names))
	var tensorHeadersBuf bytes.Buffer
	var currentDataOffset uint64

	for _, name := range names {
		info := reader.Header.Tensors[name]
		shouldQuantize := len(info.Dimensions) >= 2 && !strings.Contains(name, "norm") &&
			(info.Type == gguf.GGMLTypeF32 || info.Type == gguf.GGMLTypeF16)

		newType := info.Type
		if shouldQuantize {
			newType = targetGGMLType
		}

		numElems := info.NumElements()
		outBytes := uint64(gguf.TensorByteSize(newType, numElems))

		alignedOffset := (currentDataOffset + 31) &^ 31
		prePad := alignedOffset - currentDataOffset

		plans = append(plans, tensorPlan{
			name:           name,
			info:           info,
			shouldQuantize: shouldQuantize,
			newType:        newType,
			alignedOffset:  alignedOffset,
			prePad:         prePad,
			outBytes:       outBytes,
		})
		currentDataOffset = alignedOffset + outBytes

		// Encode tensor header entry
		must(binary.Write(&tensorHeadersBuf, binary.LittleEndian, uint64(len(name))))
		tensorHeadersBuf.WriteString(name)
		must(binary.Write(&tensorHeadersBuf, binary.LittleEndian, uint32(len(info.Dimensions))))
		for _, d := range info.Dimensions {
			must(binary.Write(&tensorHeadersBuf, binary.LittleEndian, d))
		}
		must(binary.Write(&tensorHeadersBuf, binary.LittleEndian, newType))
		must(binary.Write(&tensorHeadersBuf, binary.LittleEndian, alignedOffset))
	}

	// Open output file and wrap in a 4 MiB buffered writer
	outFile, err := os.Create(outputPath)
	if err != nil {
		log.Fatalf("Failed to create output file: %v", err)
	}
	defer outFile.Close()

	bw := bufio.NewWriterSize(outFile, 4*1024*1024)

	// Write GGUF header
	must(binary.Write(bw, binary.LittleEndian, uint32(gguf.Magic)))
	must(binary.Write(bw, binary.LittleEndian, uint32(gguf.Version3)))
	must(binary.Write(bw, binary.LittleEndian, uint64(len(plans))))
	must(binary.Write(bw, binary.LittleEndian, uint64(0))) // 0 metadata entries

	_, err = bw.Write(tensorHeadersBuf.Bytes())
	must(err)

	// Pad to 32-byte alignment before tensor data section
	headerLen := int64(4+4+8+8) + int64(tensorHeadersBuf.Len())
	dataStart := (headerLen + 31) &^ 31
	if padLen := dataStart - headerLen; padLen > 0 {
		_, err = bw.Write(make([]byte, padLen))
		must(err)
	}

	// Pass 2: Stream-quantize and write one tensor at a time (keeps peak memory O(single tensor))
	var zeroPad [32]byte
	numWorkers := runtime.NumCPU()
	for _, p := range plans {
		if p.prePad > 0 {
			_, err = bw.Write(zeroPad[:p.prePad])
			must(err)
		}

		rawData, _, err := reader.GetTensorData(p.name)
		if err != nil {
			log.Fatalf("Failed to read tensor %s: %v", p.name, err)
		}

		if p.shouldQuantize {
			var f32s []float32
			if p.info.Type == gguf.GGMLTypeF32 {
				f32s = quant.ViewF32(rawData, p.info.NumElements())
			} else {
				f32s = quant.DequantizeF16(rawData, p.info.NumElements())
			}
			processed := quantizeParallel(f32s, p.newType, numWorkers)
			_, err = bw.Write(processed)
			must(err)
		} else {
			_, err = bw.Write(rawData)
			must(err)
		}
	}

	must(bw.Flush())
	must(outFile.Close())

	totalDur := time.Since(start)
	log.Printf("Successfully quantized model to %s in %.2fs!", outputPath, totalDur.Seconds())
}

func quantizeParallel(src []float32, targetType uint32, workers int) []byte {
	numBlocks := (len(src) + 31) / 32
	if workers <= 1 || numBlocks < 256 {
		if targetType == gguf.GGMLTypeQ4_0 {
			return quant.QuantizeQ4_0(src)
		}
		return quant.QuantizeQ8_0(src)
	}

	blockBytes := 34
	if targetType == gguf.GGMLTypeQ4_0 {
		blockBytes = 18
	}
	out := make([]byte, numBlocks*blockBytes)
	blocksPerWorker := (numBlocks + workers - 1) / workers

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		startBlk := w * blocksPerWorker
		if startBlk >= numBlocks {
			break
		}
		endBlk := startBlk + blocksPerWorker
		if endBlk > numBlocks {
			endBlk = numBlocks
		}

		wg.Add(1)
		go func(sb, eb int) {
			defer wg.Done()
			startElem := sb * 32
			endElem := eb * 32
			if endElem > len(src) {
				endElem = len(src)
			}
			var chunk []byte
			if targetType == gguf.GGMLTypeQ4_0 {
				chunk = quant.QuantizeQ4_0(src[startElem:endElem])
			} else {
				chunk = quant.QuantizeQ8_0(src[startElem:endElem])
			}
			copy(out[sb*blockBytes:eb*blockBytes], chunk)
		}(startBlk, endBlk)
	}
	wg.Wait()
	return out
}

func must(err error) {
	if err != nil {
		log.Fatalf("Quantization write error: %v", err)
	}
}
