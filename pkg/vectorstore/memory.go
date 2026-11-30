package vectorstore

import (
	"cmp"
	"context"
	"fmt"
	"sort"
	"sync"
)

// entry is one stored item plus its cached unit-length vector for scoring.
type entry struct {
	item       Item
	normalized Vector
}

// memoryStoreConfig holds the options applied by NewMemoryStore.
type memoryStoreConfig struct {
	initialCapacity int
}

// MemoryStoreOption customizes a MemoryStore at construction time.
type MemoryStoreOption func(*memoryStoreConfig)

// WithInitialCapacity preallocates room for n items, avoiding rehashing when
// the approximate size is known up front. Non-positive values are ignored.
func WithInitialCapacity(n int) MemoryStoreOption {
	return func(c *memoryStoreConfig) {
		if n > 0 {
			c.initialCapacity = n
		}
	}
}

// MemoryStore is a concurrency-safe, in-memory vector store. It holds every
// vector in a map keyed by Item.ID and scans all items on each query, which
// suits tests, small batches, and transient workflows. The zero value is not
// usable; construct one with NewMemoryStore.
type MemoryStore struct {
	mu    sync.RWMutex
	dim   int
	items map[string]entry
}

// NewMemoryStore returns an empty MemoryStore. The store fixes its vector
// dimension on the first successful Add and rejects later vectors of a
// different dimension.
func NewMemoryStore(opts ...MemoryStoreOption) *MemoryStore {
	var cfg memoryStoreConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return &MemoryStore{
		items: make(map[string]entry, cfg.initialCapacity),
	}
}

// Len returns the number of items currently stored.
func (s *MemoryStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.items)
}

// Add inserts item, replacing any existing item with the same ID. The stored
// item is a deep copy, so mutating item after Add does not affect the store.
func (s *MemoryStore) Add(ctx context.Context, item Item) error {
	return s.AddBatch(ctx, []Item{item})
}

// AddBatch inserts items as one unit: it validates every item before storing
// any, so on error the store is unchanged. A later item replaces an earlier one
// with the same ID. Stored items are deep copies.
func (s *MemoryStore) AddBatch(ctx context.Context, items []Item) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("adding items: %w", err)
	}
	if len(items) == 0 {
		return nil
	}
	entries := make([]entry, len(items))
	for i, item := range items {
		if item.ID == "" {
			return fmt.Errorf("adding item %d: %w", i, ErrEmptyID)
		}
		normalized, err := Normalize(item.Vector)
		if err != nil {
			return fmt.Errorf("adding item %q: %w", item.ID, err)
		}
		entries[i] = entry{item: copyItem(item), normalized: normalized}
	}
	dim := len(items[0].Vector)

	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("adding items: %w", err)
	}
	want := cmp.Or(s.dim, dim)
	for _, item := range items {
		if len(item.Vector) != want {
			return fmt.Errorf("adding item %q: %w: got %d, want %d", item.ID, ErrDimensionMismatch, len(item.Vector), want)
		}
	}
	s.dim = want
	for _, e := range entries {
		s.items[e.item.ID] = e
	}
	return nil
}

// Delete removes the item with the given ID and reports whether an item was
// present. Deleting an unknown ID is not an error and returns false. The store's
// fixed dimension is retained after deletion, including when the last item is
// removed, so a store that has committed to a dimension keeps rejecting
// mismatched vectors.
func (s *MemoryStore) Delete(ctx context.Context, id string) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, fmt.Errorf("vectorstore: delete cancelled: %w", err)
	}
	if id == "" {
		return false, fmt.Errorf("deleting item: %w", ErrEmptyID)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return false, fmt.Errorf("vectorstore: delete cancelled: %w", err)
	}
	if _, ok := s.items[id]; !ok {
		return false, nil
	}
	delete(s.items, id)
	return true, nil
}

// Get returns the stored item with the given ID and reports whether it was
// present. The returned Item is a deep copy, so mutating it does not affect the
// store. Getting an unknown ID is not an error and returns false.
func (s *MemoryStore) Get(ctx context.Context, id string) (Item, bool, error) {
	if err := ctx.Err(); err != nil {
		return Item{}, false, fmt.Errorf("vectorstore: get cancelled: %w", err)
	}
	if id == "" {
		return Item{}, false, fmt.Errorf("getting item: %w", ErrEmptyID)
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := ctx.Err(); err != nil {
		return Item{}, false, fmt.Errorf("vectorstore: get cancelled: %w", err)
	}
	e, ok := s.items[id]
	if !ok {
		return Item{}, false, nil
	}
	return copyItem(e.item), true, nil
}

// Nearest returns up to limit neighbors ordered by descending cosine
// similarity, breaking ties by ascending Item.ID. Returned items are deep
// copies. It returns ErrInvalidLimit when limit is not positive.
func (s *MemoryStore) Nearest(ctx context.Context, vector Vector, limit int) ([]Neighbor, error) {
	return s.nearest(ctx, vector, limit)
}

// NearestMatching is like Nearest but considers only items whose metadata
// matches filter (see Item.HasMetadata), so limit counts matching items only.
func (s *MemoryStore) NearestMatching(ctx context.Context, vector Vector, limit int, filter map[string]string) ([]Neighbor, error) {
	return s.nearest(ctx, vector, limit, withFilter(filter))
}

// scanOption narrows which stored items a nearest-neighbor scan scores.
type scanOption func(*scanConfig)

type scanConfig struct {
	filter map[string]string
}

// withFilter scores only items whose metadata matches filter.
func withFilter(filter map[string]string) scanOption {
	return func(c *scanConfig) { c.filter = filter }
}

func newScanConfig(opts []scanOption) scanConfig {
	var c scanConfig
	for _, opt := range opts {
		opt(&c)
	}
	return c
}

func (s *MemoryStore) nearest(ctx context.Context, vector Vector, limit int, opts ...scanOption) ([]Neighbor, error) {
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("querying nearest: %w", err)
	}
	if limit <= 0 {
		return nil, fmt.Errorf("querying nearest: %w: %d", ErrInvalidLimit, limit)
	}
	query, err := Normalize(vector)
	if err != nil {
		return nil, fmt.Errorf("querying nearest: %w", err)
	}

	neighbors, err := s.snapshot(ctx, query, len(vector), opts...)
	if err != nil {
		return nil, err
	}

	// Sorting only touches the defensive copies in neighbors, so it runs after
	// the read lock is released to avoid blocking concurrent Add calls.
	sort.Slice(neighbors, func(i, j int) bool {
		if neighbors[i].Score != neighbors[j].Score {
			return neighbors[i].Score > neighbors[j].Score
		}
		return neighbors[i].Item.ID < neighbors[j].Item.ID
	})
	if len(neighbors) > limit {
		neighbors = neighbors[:limit]
	}
	return neighbors, nil
}

// snapshot scores every stored item selected by opts against the normalized
// query under the read lock and returns freshly copied neighbors. It enforces the store's dimension
// and honors cancellation, including on an empty store where the scan loop would
// otherwise never run. Sorting is deliberately left to the caller so it happens
// after the lock is released.
func (s *MemoryStore) snapshot(ctx context.Context, query Vector, dim int, opts ...scanOption) ([]Neighbor, error) {
	cfg := newScanConfig(opts)
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("querying nearest: %w", err)
	}
	if s.dim != 0 && dim != s.dim {
		return nil, fmt.Errorf("querying nearest: %w: got %d, want %d", ErrDimensionMismatch, dim, s.dim)
	}

	neighbors := make([]Neighbor, 0, len(s.items))
	for _, e := range s.items {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("querying nearest: scan cancelled: %w", err)
		}
		if !e.item.HasMetadata(cfg.filter) {
			continue
		}
		neighbors = append(neighbors, Neighbor{
			Item:  copyItem(e.item),
			Score: cosine(query, e.normalized),
		})
	}
	return neighbors, nil
}
