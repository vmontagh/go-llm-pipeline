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

// newStore returns a MemoryStore holding items.
func newStore(t *testing.T, items ...vectorstore.Item) *vectorstore.MemoryStore {
	t.Helper()
	s := vectorstore.NewMemoryStore()
	mustAdd(t, s, items...)
	return s
}

// emptiedStore returns a store whose only item, it, was deleted, so the store
// is empty but keeps its dimension.
func emptiedStore(t *testing.T, it vectorstore.Item) *vectorstore.MemoryStore {
	t.Helper()
	s := newStore(t, it)
	if _, err := s.Delete(t.Context(), it.ID); err != nil {
		t.Fatalf("Delete(%q) = %v, want nil", it.ID, err)
	}
	return s
}

// writeResult is what WriteTo returns and writes.
type writeResult struct {
	Out string
	N   int64
	Err error
}

// written is the result of a successful WriteTo of out.
func written(out string) writeResult { return writeResult{Out: out, N: int64(len(out))} }

func TestMemoryStoreWriteTo(t *testing.T) {
	t.Parallel()
	var (
		a         = vectorstore.Item{ID: "a", Vector: vectorstore.Vector{1, 0.5}, Metadata: map[string]string{"k2": "v2", "k1": "v1"}}
		b         = vectorstore.Item{ID: "b", Vector: vectorstore.Vector{0, 1}}
		pinned    = vectorstore.Item{ID: "p", Vector: vectorstore.Vector{1, 0, 0}}
		emptyMeta = vectorstore.Item{ID: "e", Vector: vectorstore.Vector{1, 0}, Metadata: map[string]string{}}
		badID     = vectorstore.Item{ID: invalidUTF8, Vector: vectorstore.Vector{1, 0}}
		badKey    = vectorstore.Item{ID: "a", Vector: vectorstore.Vector{1, 0}, Metadata: map[string]string{invalidUTF8: "v"}}
		badValue  = vectorstore.Item{ID: "a", Vector: vectorstore.Vector{1, 0}, Metadata: map[string]string{"k": invalidUTF8}}
	)
	tests := []struct {
		name  string
		store *vectorstore.MemoryStore
		// w is the destination; nil writes to a buffer.
		w    io.Writer
		want writeResult
	}{
		{name: "empty_store", store: newStore(t), want: written(exportEmpty)},
		{name: "items_sorted_by_id", store: newStore(t, b, a), want: written(exportTwo)},
		{name: "dimension_kept_after_deleting_every_item", store: emptiedStore(t, pinned), want: written(exportPinned)},
		{name: "empty_metadata_kept", store: newStore(t, emptyMeta), want: written(exportEmptyMetadata)},
		{name: "write_error", store: newStore(t, a), w: failingWriter{}, want: writeResult{Err: errWrite}},
		{name: "short_write", store: newStore(t, a), w: shortWriter{}, want: writeResult{N: 1, Err: io.ErrShortWrite}},
		{name: "invalid_utf8_id", store: newStore(t, badID), want: writeResult{Err: vectorstore.ErrInvalidUTF8}},
		{name: "invalid_utf8_metadata_key", store: newStore(t, badKey), want: writeResult{Err: vectorstore.ErrInvalidUTF8}},
		{name: "invalid_utf8_metadata_value", store: newStore(t, badValue), want: writeResult{Err: vectorstore.ErrInvalidUTF8}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var buf bytes.Buffer
			w := tc.w
			if w == nil {
				w = &buf
			}

			n, err := tc.store.WriteTo(w)

			got := writeResult{Out: buf.String(), N: n, Err: err}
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
		{name: "truncated_backup", r: strings.NewReader(exportTwo[:len(exportTwo)/2]), want: exportSeed, wantErr: cmpopts.AnyError},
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
// exactly like the store it was exported from, replacing what it held before.
func TestMemoryStoreExportRoundTrip(t *testing.T) {
	t.Parallel()
	threeItems := []vectorstore.Item{item("a", 1, 0.2), item("b", 0.3, 1), item("c", -1, 0.5)}
	query := vectorstore.Vector{1, 1}
	tests := []struct {
		name string
		src  *vectorstore.MemoryStore
		opts []vectorstore.NearestOption
		// wantErr is the error both stores return for query.
		wantErr error
	}{
		{name: "ranks_every_item", src: newStore(t, threeItems...)},
		{name: "metadata_filter", src: newStore(t, threeItems...), opts: []vectorstore.NearestOption{vectorstore.WithMetadata(map[string]string{fixtureMetaKey: "meta-b"})}},
		{name: "empty_store", src: newStore(t)},
		{name: "emptied_store_keeps_its_dimension", src: emptiedStore(t, item("p", 1, 0, 0)), wantErr: vectorstore.ErrDimensionMismatch},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			// dst starts with an item the import must drop, whose dimension the
			// import must replace.
			dst := newStore(t, item("old", 0, 1))

			if _, err := dst.ReadFrom(strings.NewReader(exported(t, tc.src))); err != nil {
				t.Fatalf("ReadFrom() = %v, want nil", err)
			}

			src := nearest(t, tc.src, query, tc.opts...)
			if diff := cmp.Diff(tc.wantErr, src.Err, cmpopts.EquateErrors()); diff != "" {
				t.Fatalf("source Nearest() error mismatch (-want +got):\n%s", diff)
			}
			want := nearestResult{Neighbors: src.Neighbors, Err: tc.wantErr}
			if diff := cmp.Diff(want, nearest(t, dst, query, tc.opts...), cmpopts.EquateErrors()); diff != "" {
				t.Errorf("imported Nearest() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// nearestResult is what Nearest returns.
type nearestResult struct {
	Neighbors []vectorstore.Neighbor
	Err       error
}

// nearest ranks every item in s against query.
func nearest(t *testing.T, s *vectorstore.MemoryStore, query vectorstore.Vector, opts ...vectorstore.NearestOption) nearestResult {
	t.Helper()
	neighbors, err := s.Nearest(t.Context(), query, s.Len()+1, opts...)
	return nearestResult{Neighbors: neighbors, Err: err}
}
