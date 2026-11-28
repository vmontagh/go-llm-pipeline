package observ_test

import (
	"errors"
	"net"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/vmontagh/go-llm-pipeline/pkg/observ"
)

var (
	errAccept = errors.New("accept failed")
	errClose  = errors.New("close failed")
)

type fakeAddr string

func (a fakeAddr) Network() string { return "tcp" }
func (a fakeAddr) String() string  { return string(a) }

type fakeListener struct {
	addr     fakeAddr
	closeErr error
	closed   bool
}

func (l *fakeListener) Accept() (net.Conn, error) { return nil, errAccept }
func (l *fakeListener) Addr() net.Addr            { return l.addr }

func (l *fakeListener) Close() error {
	l.closed = true
	return l.closeErr
}

func TestStartListener(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		addr     fakeAddr
		closeErr error
		wantErr  error
	}{
		{name: "loopback ipv4 serves", addr: "127.0.0.1:6060", wantErr: errAccept},
		{name: "loopback ipv6 serves", addr: "[::1]:6060", wantErr: errAccept},
		{name: "localhost serves", addr: "localhost:6060", wantErr: errAccept},
		{name: "public ipv4", addr: "203.0.113.7:6060", wantErr: observ.ErrPProfNonLoopback},
		{name: "unspecified ipv6", addr: "[::]:6060", wantErr: observ.ErrPProfNonLoopback},
		{name: "empty host", addr: ":6060", wantErr: observ.ErrPProfNonLoopback},
		{name: "non-localhost hostname", addr: "example.com:6060", wantErr: observ.ErrPProfNonLoopback},
		{name: "address without port", addr: "127.0.0.1", wantErr: observ.ErrInvalidAddress},
		{name: "close error on rejection", addr: "203.0.113.7:6060", closeErr: errClose, wantErr: errClose},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			l := &fakeListener{addr: tc.addr, closeErr: tc.closeErr}

			err := observ.NewServer(string(tc.addr)).StartListener(l)

			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("StartListener(%q) error mismatch (-want +got):\n%s", tc.addr, diff)
			}
			if !l.closed {
				t.Errorf("StartListener(%q) left the listener open, want it closed", tc.addr)
			}
		})
	}
}

func TestStart(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		addr    string
		wantErr error
	}{
		{name: "loopback ipv4", addr: "127.0.0.1:0"},
		{name: "localhost", addr: "localhost:0"},
		{name: "unspecified ipv4", addr: "0.0.0.0:0", wantErr: observ.ErrPProfNonLoopback},
		{name: "address without port", addr: "127.0.0.1", wantErr: observ.ErrInvalidAddress},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := newStoppedServer(t, tc.addr)

			err := srv.Start()

			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("Start() on %q error mismatch (-want +got):\n%s", tc.addr, diff)
			}
		})
	}
}

func newStoppedServer(t *testing.T, addr string) *observ.Server {
	t.Helper()
	srv := observ.NewServer(addr)
	if err := srv.Stop(t.Context()); err != nil {
		t.Fatalf("Stop() = %v, want nil", err)
	}
	return srv
}
