package vectorstore_test

import (
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/vmontagh/go-llm-pipeline/pkg/vectorstore"
)

var (
	_ io.WriterTo   = (*vectorstore.MemoryStore)(nil)
	_ io.ReaderFrom = (*vectorstore.MemoryStore)(nil)

	errWrite = errors.New("write failed")
	errRead  = errors.New("read failed")
)

const (
	exportEmpty  = `{"version":1,"dimension":0,"items":[]}`
	exportSeed   = `{"version":1,"dimension":2,"items":[{"id":"seed","vector":[0,1]}]}`
	exportTwo    = `{"version":1,"dimension":2,"items":[{"id":"a","vector":[1,0.5],"metadata":{"k1":"v1","k2":"v2"}},{"id":"b","vector":[0,1]}]}`
	exportPinned = `{"version":1,"dimension":3,"items":[]}`
	// exportEmptyMetadata keeps an empty map apart from nil metadata.
	exportEmptyMetadata = `{"version":1,"dimension":2,"items":[{"id":"e","vector":[1,0],"metadata":{}}]}`
	invalidUTF8         = "\xff"
)

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errWrite }

// shortWriter accepts only the first byte of each write and reports no error.
type shortWriter struct{}

func (shortWriter) Write(p []byte) (int, error) { return min(len(p), 1), nil }

// exported returns what s.WriteTo writes.
func exported(t *testing.T, s *vectorstore.MemoryStore) string {
	t.Helper()
	var buf bytes.Buffer
	if _, err := s.WriteTo(&buf); err != nil {
		t.Fatalf("WriteTo() = %v, want nil", err)
	}
	return buf.String()
}

func TestMemoryStoreWriteTo(t *testing.T) {
	t.Parallel()

	a := vectorstore.Item{ID: "a", Vector: vectorstore.Vector{1, 0.5}, Metadata: map[string]string{"k2": "v2", "k1": "v1"}}
	b := vectorstore.Item{ID: "b", Vector: vectorstore.Vector{0, 1}}
	pinned := vectorstore.Item{ID: "p", Vector: vectorstore.Vector{1, 0, 0}}

	type result struct {
		Out string
		N   int64
		Err error
	}
	tests := []struct {
		name   string
		seed   []vectorstore.Item
		delete string
		w      io.Writer
		want   result
	}{
		{name: "empty_store", want: result{Out: exportEmpty, N: int64(len(exportEmpty))}},
		{name: "items_sorted_by_id", seed: []vectorstore.Item{b, a}, want: result{Out: exportTwo, N: int64(len(exportTwo))}},
		{name: "dimension_kept_after_deleting_every_item", seed: []vectorstore.Item{pinned}, delete: pinned.ID, want: result{Out: exportPinned, N: int64(len(exportPinned))}},
		{name: "write_error", seed: []vectorstore.Item{a}, w: failingWriter{}, want: result{Err: errWrite}},
		{name: "short_write", seed: []vectorstore.Item{a}, w: shortWriter{}, want: result{N: 1, Err: io.ErrShortWrite}},
		{name: "empty_metadata_kept", seed: []vectorstore.Item{{ID: "e", Vector: vectorstore.Vector{1, 0}, Metadata: map[string]string{}}}, want: result{Out: exportEmptyMetadata, N: int64(len(exportEmptyMetadata))}},
		{name: "invalid_utf8_id", seed: []vectorstore.Item{{ID: invalidUTF8, Vector: vectorstore.Vector{1, 0}}}, want: result{Err: vectorstore.ErrInvalidUTF8}},
		{name: "invalid_utf8_metadata_key", seed: []vectorstore.Item{{ID: "a", Vector: vectorstore.Vector{1, 0}, Metadata: map[string]string{invalidUTF8: "v"}}}, want: result{Err: vectorstore.ErrInvalidUTF8}},
		{name: "invalid_utf8_metadata_value", seed: []vectorstore.Item{{ID: "a", Vector: vectorstore.Vector{1, 0}, Metadata: map[string]string{"k": invalidUTF8}}}, want: result{Err: vectorstore.ErrInvalidUTF8}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			s := vectorstore.NewMemoryStore()
			mustAdd(t, s, tc.seed...)
			if tc.delete != "" {
				if _, err := s.Delete(t.Context(), tc.delete); err != nil {
					t.Fatalf("Delete(%q) = %v, want nil", tc.delete, err)
				}
			}
			var buf bytes.Buffer
			w := tc.w
			if w == nil {
				w = &buf
			}

			n, err := s.WriteTo(w)

			got := result{Out: buf.String(), N: n, Err: err}
			if diff := cmp.Diff(tc.want, got, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("WriteTo() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestMemoryStoreReadFrom checks that valid input replaces the contents and
// that invalid input leaves the store unchanged.
func TestMemoryStoreReadFrom(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		r       io.Reader
		want    string
		wantErr error
	}{
		{name: "replaces_contents", r: strings.NewReader(exportTwo), want: exportTwo},
		{name: "empty_metadata_kept", r: strings.NewReader(exportEmptyMetadata), want: exportEmptyMetadata},
		{name: "empty_items_keep_the_dimension", r: strings.NewReader(exportPinned), want: exportPinned},
		{name: "read_error", r: iotest.ErrReader(errRead), want: exportSeed, wantErr: errRead},
		{name: "unsupported_version", r: strings.NewReader(`{"version":2,"dimension":2,"items":[]}`), want: exportSeed, wantErr: vectorstore.ErrUnsupportedVersion},
		{name: "missing_version", r: strings.NewReader(`{"dimension":2,"items":[]}`), want: exportSeed, wantErr: vectorstore.ErrUnsupportedVersion},
		{name: "negative_dimension", r: strings.NewReader(`{"version":1,"dimension":-1,"items":[]}`), want: exportSeed, wantErr: vectorstore.ErrDimensionMismatch},
		{name: "item_differs_from_dimension", r: strings.NewReader(`{"version":1,"dimension":3,"items":[{"id":"a","vector":[1,0]}]}`), want: exportSeed, wantErr: vectorstore.ErrDimensionMismatch},
		{name: "items_differ_in_dimension", r: strings.NewReader(`{"version":1,"dimension":2,"items":[{"id":"a","vector":[1,0]},{"id":"b","vector":[1,0,0]}]}`), want: exportSeed, wantErr: vectorstore.ErrDimensionMismatch},
		{name: "empty_id", r: strings.NewReader(`{"version":1,"dimension":2,"items":[{"id":"","vector":[1,0]}]}`), want: exportSeed, wantErr: vectorstore.ErrEmptyID},
		{name: "duplicate_id", r: strings.NewReader(`{"version":1,"dimension":2,"items":[{"id":"a","vector":[1,0]},{"id":"a","vector":[0,1]}]}`), want: exportSeed, wantErr: vectorstore.ErrDuplicateID},
		{name: "zero_vector", r: strings.NewReader(`{"version":1,"dimension":2,"items":[{"id":"a","vector":[0,0]}]}`), want: exportSeed, wantErr: vectorstore.ErrInvalidVector},
		{name: "empty_vector", r: strings.NewReader(`{"version":1,"dimension":0,"items":[{"id":"a","vector":[]}]}`), want: exportSeed, wantErr: vectorstore.ErrEmptyVector},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			s := vectorstore.NewMemoryStore()
			mustAdd(t, s, vectorstore.Item{ID: "seed", Vector: vectorstore.Vector{0, 1}})

			_, err := s.ReadFrom(tc.r)

			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("ReadFrom() error mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.want, exported(t, s)); diff != "" {
				t.Errorf("contents after ReadFrom() (-want +got):\n%s", diff)
			}
		})
	}
}

// TestMemoryStoreExportRoundTrip checks that an imported store answers queries
// exactly like the store it was exported from.
func TestMemoryStoreExportRoundTrip(t *testing.T) {
	t.Parallel()
	src := vectorstore.NewMemoryStore()
	mustAdd(t, src, item("a", 1, 0.2), item("b", 0.3, 1), item("c", -1, 0.5))
	var buf bytes.Buffer
	if _, err := src.WriteTo(&buf); err != nil {
		t.Fatalf("WriteTo() = %v, want nil", err)
	}
	dst := vectorstore.NewMemoryStore()

	if _, err := dst.ReadFrom(&buf); err != nil {
		t.Fatalf("ReadFrom() = %v, want nil", err)
	}

	query := vectorstore.Vector{1, 1}
	want, err := src.Nearest(t.Context(), query, src.Len())
	if err != nil {
		t.Fatalf("source Nearest() = %v, want nil", err)
	}
	got, err := dst.Nearest(t.Context(), query, src.Len())
	if err != nil {
		t.Fatalf("imported Nearest() = %v, want nil", err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("imported Nearest() mismatch (-want +got):\n%s", diff)
	}
}
