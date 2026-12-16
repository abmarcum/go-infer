package distributed

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"sync"
	"time"
)

// Persistent binary frame opcodes for zero-HTTP-overhead TCP/Unix-socket cluster RPCs.
const (
	OpPipelineForward byte = 1
	OpTPReduce        byte = 2
	OpHealth          byte = 3

	streamStatusOK  byte = 0
	streamStatusErr byte = 1

	maxStreamFrameBytes = 32 * 1024 * 1024 // 32 MiB max frame
)

func isStreamPeer(addr string) bool {
	return strings.HasPrefix(addr, "tcp://") || strings.HasPrefix(addr, "unix://")
}

func parseStreamAddr(addr string) (network, target string, err error) {
	switch {
	case strings.HasPrefix(addr, "tcp://"):
		return "tcp", strings.TrimPrefix(addr, "tcp://"), nil
	case strings.HasPrefix(addr, "unix://"):
		return "unix", strings.TrimPrefix(addr, "unix://"), nil
	default:
		return "", "", fmt.Errorf("unsupported stream address %q (expected tcp:// or unix://)", addr)
	}
}

func writeStreamFrame(w io.Writer, op byte, payload []byte) error {
	if len(payload) > maxStreamFrameBytes {
		return fmt.Errorf("stream frame payload %d exceeds limit %d", len(payload), maxStreamFrameBytes)
	}
	var hdr [5]byte
	hdr[0] = op
	binary.LittleEndian.PutUint32(hdr[1:5], uint32(len(payload)))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(payload) > 0 {
		if _, err := w.Write(payload); err != nil {
			return err
		}
	}
	return nil
}

func readStreamFrame(r io.Reader) (byte, []byte, error) {
	var hdr [5]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return 0, nil, err
	}
	n := int(binary.LittleEndian.Uint32(hdr[1:5]))
	if n < 0 || n > maxStreamFrameBytes {
		return 0, nil, fmt.Errorf("stream frame length %d out of bounds", n)
	}
	payload := make([]byte, n)
	if n > 0 {
		if _, err := io.ReadFull(r, payload); err != nil {
			return 0, nil, err
		}
	}
	return hdr[0], payload, nil
}

type pooledConn struct {
	conn net.Conn
	br   *bufio.Reader
	bw   *bufio.Writer
}

// StreamConnPool manages persistent TCP and Unix domain socket connections for low-latency TP/PP RPCs.
type StreamConnPool struct {
	Timeout     time.Duration
	MaxPerPeer  int
	mu          sync.Mutex
	idle        map[string][]*pooledConn
	closed      bool
}

// NewStreamConnPool creates a persistent binary connection pool.
func NewStreamConnPool(timeout time.Duration) *StreamConnPool {
	if timeout <= 0 {
		timeout = 5 * time.Second
	}
	return &StreamConnPool{
		Timeout:    timeout,
		MaxPerPeer: 8,
		idle:       make(map[string][]*pooledConn),
	}
}

func (p *StreamConnPool) get(ctx context.Context, addr string) (*pooledConn, error) {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil, errors.New("stream connection pool closed")
	}
	conns := p.idle[addr]
	if n := len(conns); n > 0 {
		pc := conns[n-1]
		p.idle[addr] = conns[:n-1]
		p.mu.Unlock()
		return pc, nil
	}
	p.mu.Unlock()

	network, target, err := parseStreamAddr(addr)
	if err != nil {
		return nil, err
	}
	dialer := &net.Dialer{
		Timeout:   p.Timeout,
		KeepAlive: 30 * time.Second,
	}
	if ctx == nil {
		ctx = context.Background()
	}
	conn, err := dialer.DialContext(ctx, network, target)
	if err != nil {
		return nil, err
	}
	if tcp, ok := conn.(*net.TCPConn); ok {
		_ = tcp.SetNoDelay(true)
	}
	return &pooledConn{
		conn: conn,
		br:   bufio.NewReaderSize(conn, 64*1024),
		bw:   bufio.NewWriterSize(conn, 64*1024),
	}, nil
}

func (p *StreamConnPool) put(addr string, pc *pooledConn) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || len(p.idle[addr]) >= p.MaxPerPeer {
		_ = pc.conn.Close()
		return
	}
	p.idle[addr] = append(p.idle[addr], pc)
}

// Call executes one binary RPC frame exchange over a pooled persistent connection,
// retrying once on a fresh socket if a pooled idle connection was closed by the peer.
func (p *StreamConnPool) Call(ctx context.Context, addr string, op byte, reqPayload []byte) ([]byte, error) {
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		pc, err := p.get(ctx, addr)
		if err != nil {
			return nil, err
		}

		deadline := time.Now().Add(p.Timeout)
		if ctx != nil {
			if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
				deadline = dl
			}
		}
		_ = pc.conn.SetDeadline(deadline)

		if err := writeStreamFrame(pc.bw, op, reqPayload); err != nil {
			_ = pc.conn.Close()
			lastErr = err
			continue
		}
		if err := pc.bw.Flush(); err != nil {
			_ = pc.conn.Close()
			lastErr = err
			continue
		}

		status, respPayload, err := readStreamFrame(pc.br)
		if err != nil {
			_ = pc.conn.Close()
			lastErr = err
			continue
		}

		_ = pc.conn.SetDeadline(time.Time{})
		p.put(addr, pc)

		if status != streamStatusOK {
			return nil, fmt.Errorf("remote stream RPC error: %s", string(respPayload))
		}
		return respPayload, nil
	}
	return nil, lastErr
}

// Ping verifies a TCP/UDS stream peer is responsive.
func (p *StreamConnPool) Ping(ctx context.Context, addr string) error {
	_, err := p.Call(ctx, addr, OpHealth, nil)
	return err
}

// Close closes all idle sockets in the pool.
func (p *StreamConnPool) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed = true
	for k, list := range p.idle {
		for _, pc := range list {
			_ = pc.conn.Close()
		}
		delete(p.idle, k)
	}
}

// StreamHandlers defines server-side callbacks for persistent binary TCP/Unix-socket RPCs.
type StreamHandlers struct {
	OnPipelineForward func(req *PipelineStageRequest) (*PipelineStageResponse, error)
	OnTPReduce        func(req *TPReduceRequest) (*TPReduceResponse, error)
}

// StreamServer serves length-prefixed binary RPCs over persistent TCP or Unix domain sockets.
type StreamServer struct {
	Handlers StreamHandlers

	mu     sync.Mutex
	ln     net.Listener
	closed bool
	wg     sync.WaitGroup
}

// NewStreamServer constructs a binary persistent stream server.
func NewStreamServer(handlers StreamHandlers) *StreamServer {
	return &StreamServer{Handlers: handlers}
}

// Serve accepts persistent binary connections on ln until Close is called.
func (s *StreamServer) Serve(ln net.Listener) error {
	s.mu.Lock()
	s.ln = ln
	s.mu.Unlock()

	for {
		conn, err := ln.Accept()
		if err != nil {
			s.mu.Lock()
			closed := s.closed
			s.mu.Unlock()
			if closed {
				return nil
			}
			return err
		}
		if tcp, ok := conn.(*net.TCPConn); ok {
			_ = tcp.SetNoDelay(true)
			_ = tcp.SetKeepAlive(true)
			_ = tcp.SetKeepAlivePeriod(30 * time.Second)
		}
		s.wg.Add(1)
		go func(c net.Conn) {
			defer s.wg.Done()
			s.handleConn(c)
		}(conn)
	}
}

func (s *StreamServer) handleConn(conn net.Conn) {
	defer conn.Close()
	br := bufio.NewReaderSize(conn, 64*1024)
	bw := bufio.NewWriterSize(conn, 64*1024)

	for {
		_ = conn.SetReadDeadline(time.Now().Add(90 * time.Second))
		op, payload, err := readStreamFrame(br)
		if err != nil {
			return
		}

		status := streamStatusOK
		var respBytes []byte

		switch op {
		case OpHealth:
			respBytes = []byte("ok")
		case OpPipelineForward:
			if s.Handlers.OnPipelineForward == nil {
				status = streamStatusErr
				respBytes = []byte("pipeline forward handler not configured")
			} else if req, decErr := DecodePipelineRequest(newByteReader(payload)); decErr != nil {
				status = streamStatusErr
				respBytes = []byte(decErr.Error())
			} else if resp, fnErr := s.Handlers.OnPipelineForward(req); fnErr != nil {
				status = streamStatusErr
				respBytes = []byte(fnErr.Error())
			} else if enc, encErr := EncodePipelineResponse(resp); encErr != nil {
				status = streamStatusErr
				respBytes = []byte(encErr.Error())
			} else {
				respBytes = enc
			}
		case OpTPReduce:
			if s.Handlers.OnTPReduce == nil {
				status = streamStatusErr
				respBytes = []byte("tp reduce handler not configured")
			} else if req, decErr := DecodeTPReduceRequest(newByteReader(payload)); decErr != nil {
				status = streamStatusErr
				respBytes = []byte(decErr.Error())
			} else if resp, fnErr := s.Handlers.OnTPReduce(req); fnErr != nil {
				status = streamStatusErr
				respBytes = []byte(fnErr.Error())
			} else if enc, encErr := EncodeTPReduceResponse(resp); encErr != nil {
				status = streamStatusErr
				respBytes = []byte(encErr.Error())
			} else {
				respBytes = enc
			}
		default:
			status = streamStatusErr
			respBytes = []byte(fmt.Sprintf("unknown opcode %d", op))
		}

		_ = conn.SetWriteDeadline(time.Now().Add(30 * time.Second))
		if err := writeStreamFrame(bw, status, respBytes); err != nil {
			return
		}
		if err := bw.Flush(); err != nil {
			return
		}
	}
}

// Close stops accepting new connections and waits for active handlers to finish.
func (s *StreamServer) Close() error {
	s.mu.Lock()
	s.closed = true
	ln := s.ln
	s.mu.Unlock()
	var err error
	if ln != nil {
		err = ln.Close()
	}
	s.wg.Wait()
	return err
}

type byteSliceReader struct {
	b   []byte
	off int
}

func newByteReader(b []byte) *byteSliceReader {
	return &byteSliceReader{b: b}
}

func (r *byteSliceReader) Read(p []byte) (int, error) {
	if r.off >= len(r.b) {
		return 0, io.EOF
	}
	n := copy(p, r.b[r.off:])
	r.off += n
	return n, nil
}
