//go:build (unix && !aix) || windows

package appendfile_test

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/vmontagh/go-llm-pipeline/internal/appendfile"
)

type otherHandle int

const (
	noOtherHandle otherHandle = iota
	otherHandleLocked
	otherHandleClosed
)

func TestLock(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		other   otherHandle
		wantErr error
	}{
		{name: "unlocked file", other: noOtherHandle},
		{name: "locked by another handle", other: otherHandleLocked, wantErr: appendfile.ErrLocked},
		{name: "released when the other handle closes", other: otherHandleClosed},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			path := filepath.Join(t.TempDir(), fileName)
			arrangeOtherHandle(t, path, tc.other)

			err := appendfile.Lock(openReadWrite(t, path))

			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("Lock(%q) error mismatch (-want +got):\n%s", path, diff)
			}
		})
	}
}

func arrangeOtherHandle(t *testing.T, path string, state otherHandle) {
	t.Helper()
	if state == noOtherHandle {
		return
	}
	other := openReadWrite(t, path)
	if err := appendfile.Lock(other); err != nil {
		t.Fatalf("Lock(other) = %v, want nil", err)
	}
	if state != otherHandleClosed {
		return
	}
	if err := other.Close(); err != nil {
		t.Fatalf("closing other handle: %v", err)
	}
}

func openReadWrite(t *testing.T, path string) *os.File {
	t.Helper()
	f, err := appendfile.OpenReadWrite(path, permOwnerOnly)
	if err != nil {
		t.Fatalf("OpenReadWrite(%q) = %v, want nil", path, err)
	}
	t.Cleanup(func() {
		if err := f.Close(); err != nil && !errors.Is(err, os.ErrClosed) {
			t.Errorf("closing %q: %v", path, err)
		}
	})
	return f
}
