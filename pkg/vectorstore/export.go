package vectorstore

import (
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"
	"unicode/utf8"
)

// exportVersion identifies the WriteTo encoding; ReadFrom rejects any other.
const exportVersion = 1

type exportFile struct {
	Version   int          `json:"version"`
	Dimension int          `json:"dimension"`
	Items     []exportItem `json:"items"`
}

type exportItem struct {
	ID       string            `json:"id"`
	Vector   Vector            `json:"vector"`
	Metadata map[string]string `json:"metadata,omitzero"`
}

// WriteTo writes the store's dimension and items to w as versioned JSON. Items
// are ordered by ID, so stores with equal contents write identical bytes. It
// implements [io.WriterTo]; read the data back with ReadFrom. It returns
// ErrInvalidUTF8 when an ID or metadata string is not valid UTF-8, because
// JSON cannot hold those bytes and would silently replace them.
func (s *MemoryStore) WriteTo(w io.Writer) (int64, error) {
	f, err := s.export()
	if err != nil {
		return 0, fmt.Errorf("exporting store: %w", err)
	}
	data, err := json.Marshal(f)
	if err != nil {
		return 0, fmt.Errorf("exporting store: %w", err)
	}
	n, err := w.Write(data)
	if err == nil && n < len(data) {
		// A short write without an error would leave a truncated backup.
		err = io.ErrShortWrite
	}
	if err != nil {
		return int64(n), fmt.Errorf("exporting store: %w", err)
	}
	return int64(n), nil
}

// export snapshots the store, then checks and sorts the copy without holding
// the lock, so writers are blocked only while the items are copied.
func (s *MemoryStore) export() (exportFile, error) {
	f := s.snapshotExport()
	for _, it := range f.Items {
		if err := checkUTF8(Item(it)); err != nil {
			return exportFile{}, err
		}
	}
	slices.SortFunc(f.Items, func(a, b exportItem) int { return strings.Compare(a.ID, b.ID) })
	return f, nil
}

// snapshotExport copies the store, unsorted, under the read lock. Stored
// slices and maps are never mutated in place, so sharing them is safe.
func (s *MemoryStore) snapshotExport() exportFile {
	s.mu.RLock()
	defer s.mu.RUnlock()
	items := make([]exportItem, 0, len(s.items))
	for _, e := range s.items {
		items = append(items, exportItem(e.item))
	}
	return exportFile{Version: exportVersion, Dimension: s.dim, Items: items}
}

// checkUTF8 returns ErrInvalidUTF8 when the item's ID or metadata is not valid
// UTF-8.
func checkUTF8(it Item) error {
	if !utf8.ValidString(it.ID) {
		return fmt.Errorf("item %q: %w: id", it.ID, ErrInvalidUTF8)
	}
	for k, v := range it.Metadata {
		if !utf8.ValidString(k) || !utf8.ValidString(v) {
			return fmt.Errorf("item %q: %w: metadata %q", it.ID, ErrInvalidUTF8, k)
		}
	}
	return nil
}

// ReadFrom reads r to EOF and replaces the store's contents with data written
// by WriteTo. It validates the whole input first, so on error the store is
// unchanged. It returns ErrUnsupportedVersion for another encoding version and
// the same item errors as AddBatch, plus ErrDuplicateID. It implements
// [io.ReaderFrom].
func (s *MemoryStore) ReadFrom(r io.Reader) (int64, error) {
	data, err := io.ReadAll(r)
	n := int64(len(data))
	if err != nil {
		return n, fmt.Errorf("importing store: %w", err)
	}
	var f exportFile
	if err := json.Unmarshal(data, &f); err != nil {
		return n, fmt.Errorf("importing store: %w", err)
	}
	entries, err := f.entries()
	if err != nil {
		return n, fmt.Errorf("importing store: %w", err)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.dim = f.Dimension
	s.items = entries
	return n, nil
}

// entries validates f and returns its items keyed by ID with cached unit
// vectors.
func (f exportFile) entries() (map[string]entry, error) {
	if f.Version != exportVersion {
		return nil, fmt.Errorf("%w: %d", ErrUnsupportedVersion, f.Version)
	}
	if f.Dimension < 0 {
		return nil, fmt.Errorf("%w: negative dimension %d", ErrDimensionMismatch, f.Dimension)
	}
	items := make([]Item, len(f.Items))
	for i, it := range f.Items {
		items[i] = Item(it)
	}
	normalized, err := normalizeItems(items)
	if err != nil {
		return nil, err
	}
	entries := make(map[string]entry, len(items))
	for i, item := range items {
		if len(item.Vector) != f.Dimension {
			return nil, fmt.Errorf("item %q: %w: got %d, want %d", item.ID, ErrDimensionMismatch, len(item.Vector), f.Dimension)
		}
		entries[item.ID] = entry{item: item, normalized: normalized[i]}
	}
	return entries, nil
}
