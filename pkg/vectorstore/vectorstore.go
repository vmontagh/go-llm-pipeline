// Package vectorstore provides an optional, local-first, dependency-free
// toolkit for semantic similarity, deduplication, and basic clustering over
// caller-supplied embedding vectors.
//
// The package deliberately does not compute embeddings itself: callers own the
// choice of embedding model and inject the resulting vectors. This keeps the
// core module dependency-light. The MVP ships an in-memory implementation
// ([MemoryStore]); the sqlitestore subpackage adds a persistent, SQLite-backed
// store behind the same method set.
//
// All operations run fully offline. The cosine-based APIs — [MemoryStore.Nearest],
// [FindDuplicates], and [ClusterItems] — score similarity as cosine similarity
// over normalized vectors, so scores lie in the range [-1, 1] where 1 is
// identical direction, 0 is orthogonal, and -1 is opposite. [ClusterByDistance]
// generalizes the clustering core to any caller-supplied [Metric] (time, geo,
// or other distances), so it is not limited to cosine or to items that carry
// vectors.
package vectorstore

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
)

// Sentinel errors returned by the package. Callers use errors.Is to detect a
// category without inspecting error text.
var (
	// ErrEmptyID is returned when an Item has no identifier.
	ErrEmptyID = errors.New("empty id")
	// ErrDuplicateID is returned when a slice of items contains the same ID
	// more than once, which would make pair and cluster output ambiguous.
	ErrDuplicateID = errors.New("duplicate id")
	// ErrEmptyVector is returned when a vector has no components.
	ErrEmptyVector = errors.New("empty vector")
	// ErrInvalidVector is returned when a vector contains a non-finite
	// component or has zero magnitude, for which cosine similarity is
	// undefined.
	ErrInvalidVector = errors.New("invalid vector")
	// ErrDimensionMismatch is returned when a vector's dimension differs from
	// the dimension the store or comparison expects.
	ErrDimensionMismatch = errors.New("dimension mismatch")
	// ErrInvalidLimit is returned when a nearest-neighbor limit is not
	// positive.
	ErrInvalidLimit = errors.New("invalid limit")
	// ErrInvalidThreshold is returned when a similarity threshold is NaN or
	// falls outside the cosine range [-1, 1].
	ErrInvalidThreshold = errors.New("invalid threshold")
	// ErrNilMetric is returned when [ClusterByDistance] is called with a nil
	// metric, which has no distance to evaluate.
	ErrNilMetric = errors.New("nil metric")
	// ErrUnsupportedVersion is returned by [MemoryStore.ReadFrom] when the
	// input was written in an encoding version it does not read.
	ErrUnsupportedVersion = errors.New("unsupported version")
	// ErrInvalidUTF8 is returned by MemoryStore.WriteTo when an ID or metadata
	// string is not valid UTF-8 and so cannot be saved exactly.
	ErrInvalidUTF8 = errors.New("invalid utf-8")
)

// Vector is an embedding vector. Callers pass raw vectors; stores and helpers
// normalize them internally as needed for similarity scoring.
type Vector []float64

// Item is a single indexed embedding together with caller-owned metadata. The
// ID must be stable and unique within a store; adding an Item with an existing
// ID replaces the prior entry.
type Item struct {
	// ID is the stable, unique identifier for the embedding.
	ID string
	// Vector is the embedding itself.
	Vector Vector
	// Metadata is optional caller-owned data carried alongside the vector. It
	// is copied on input and output so stored data cannot be mutated through a
	// shared reference.
	Metadata map[string]string
}

// HasMetadata reports whether every key in filter is present in the item's
// metadata with the same value. An empty filter matches every item.
func (i Item) HasMetadata(filter map[string]string) bool {
	for k, want := range filter {
		if got, ok := i.Metadata[k]; !ok || got != want {
			return false
		}
	}
	return true
}

// NearestOption narrows a Nearest query.
type NearestOption func(*NearestOptions)

// NearestOptions is the query configuration built from NearestOption values.
// Store implementations build it with NewNearestOptions.
type NearestOptions struct {
	// Metadata keeps only items for which Item.HasMetadata(Metadata) is true.
	Metadata map[string]string
}

// WithMetadata limits Nearest to items whose metadata contains every key of
// filter with the same value, so limit counts matching items only.
func WithMetadata(filter map[string]string) NearestOption {
	return func(o *NearestOptions) { o.Metadata = filter }
}

// NewNearestOptions applies opts in order to a zero NearestOptions, skipping
// nil options so callers can build option lists conditionally.
func NewNearestOptions(opts ...NearestOption) NearestOptions {
	var o NearestOptions
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		opt(&o)
	}
	return o
}

// Matches reports whether item passes every condition in o.
func (o NearestOptions) Matches(item Item) bool {
	return item.HasMetadata(o.Metadata)
}

// Neighbor is a single nearest-neighbor result. Score is the cosine similarity
// between the query vector and Item's vector.
type Neighbor struct {
	// Item is the matched, defensively copied item.
	Item Item
	// Score is the cosine similarity in [-1, 1], higher is more similar.
	Score float64
}

// Normalize returns a unit-length copy of v. It rejects empty vectors, vectors
// with non-finite components, and zero-magnitude vectors, for which cosine
// similarity is undefined.
//
// Components are scaled by the largest absolute value before the sum of squares
// is formed. This keeps the intermediate magnitude near 1, so very large
// components do not overflow to +Inf (which would cache a valid vector as all
// zeros) and very small components do not underflow to 0.
func Normalize(v Vector) (Vector, error) {
	if len(v) == 0 {
		return nil, ErrEmptyVector
	}
	var maxAbs float64
	for _, x := range v {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil, fmt.Errorf("%w: non-finite component", ErrInvalidVector)
		}
		if a := math.Abs(x); a > maxAbs {
			maxAbs = a
		}
	}
	if maxAbs == 0 {
		return nil, fmt.Errorf("%w: zero magnitude", ErrInvalidVector)
	}
	var sum float64
	for _, x := range v {
		scaled := x / maxAbs
		sum += scaled * scaled
	}
	root := math.Sqrt(sum)
	out := make(Vector, len(v))
	for i, x := range v {
		out[i] = (x / maxAbs) / root
	}
	return out, nil
}

// dot returns the dot product of two equal-length vectors. Callers guarantee
// equal length via dimension enforcement.
func dot(a, b Vector) float64 {
	var sum float64
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// cosine returns the cosine similarity of two unit vectors. It returns exactly
// 1 for identical and -1 for antipodal normalized vectors — cases where
// independent normalization would otherwise land a few ULPs off the endpoint —
// and clamps any other result into the valid [-1, 1] range without perturbing
// it. Distinct directions therefore keep their true score (which may sit just
// below 1) rather than being snapped to an endpoint.
//
// It assumes both inputs are already unit-length and of equal dimension;
// callers guarantee this via [Normalize] and dimension enforcement. The
// validated public entry point is [Cosine].
func cosine(a, b Vector) float64 {
	if slices.Equal(a, b) {
		return 1
	}
	if antipodal(a, b) {
		return -1
	}
	return clampUnit(dot(a, b))
}

// Cosine returns the cosine similarity of a and b in the range [-1, 1]. Unlike
// the internal fast path it validates its inputs: it returns [ErrDimensionMismatch]
// when the vectors differ in length, and normalizes both inputs via [Normalize],
// propagating [ErrEmptyVector] or [ErrInvalidVector] for an empty, non-finite,
// or zero-magnitude vector. Scores match [MemoryStore.Nearest] exactly, with 1
// for identical and -1 for antipodal directions preserved at the endpoints.
func Cosine(a, b Vector) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("cosine: %w: got %d, want %d", ErrDimensionMismatch, len(a), len(b))
	}
	na, err := Normalize(a)
	if err != nil {
		return 0, fmt.Errorf("cosine: %w", err)
	}
	nb, err := Normalize(b)
	if err != nil {
		return 0, fmt.Errorf("cosine: %w", err)
	}
	return cosine(na, nb), nil
}

// CosineUnit returns the cosine similarity of two vectors that are ALREADY
// normalized (unit-length), in the range [-1, 1]. It is the validated,
// exported entry point to the same fast path [MemoryStore.Nearest] uses
// internally: callers that normalize once (for example a query) and normalize
// or pre-store their other operand can score without re-normalizing on every
// call, avoiding an O(n*dim) pass. It returns [ErrDimensionMismatch] when the
// vectors differ in length, and [ErrEmptyVector] for empty input, matching
// [Cosine]. Behavior is undefined if either input is not unit-length; use
// [Cosine] when the inputs are not already normalized. For unit-length inputs
// scores agree with [Cosine] only up to floating-point rounding, because
// [Cosine] normalizes its inputs again: a 45-degree pair can differ in the last
// bit, so compare scores against a threshold with a tolerance. The endpoints
// stay exact: 1 for identical and -1 for antipodal directions.
func CosineUnit(a, b Vector) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("cosine: %w: got %d, want %d", ErrDimensionMismatch, len(a), len(b))
	}
	if len(a) == 0 {
		return 0, fmt.Errorf("cosine: %w", ErrEmptyVector)
	}
	return cosine(a, b), nil
}

// antipodal reports whether a equals -b component-wise, i.e. the two unit
// vectors point in exactly opposite directions.
func antipodal(a, b Vector) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != -b[i] {
			return false
		}
	}
	return true
}

// clampUnit constrains s to the valid cosine range [-1, 1], correcting only
// floating-point excursions past an endpoint.
func clampUnit(s float64) float64 {
	switch {
	case s > 1:
		return 1
	case s < -1:
		return -1
	default:
		return s
	}
}

// normalizeItems validates every item and returns their unit-length vectors,
// positionally aligned with items. It enforces non-empty, unique IDs, valid
// vectors, and a single shared dimension, so batch helpers such as
// [FindDuplicates] and [ClusterItems] apply the same validation the store does
// regardless of how many items are supplied. Normalizing once here also avoids
// re-normalizing the same vector across the pairwise comparison loops.
func normalizeItems(items []Item) ([]Vector, error) {
	normalized := make([]Vector, len(items))
	seen := make(map[string]struct{}, len(items))
	dim := 0
	for i, item := range items {
		if item.ID == "" {
			return nil, ErrEmptyID
		}
		if _, ok := seen[item.ID]; ok {
			return nil, fmt.Errorf("%w: %q", ErrDuplicateID, item.ID)
		}
		seen[item.ID] = struct{}{}
		nv, err := Normalize(item.Vector)
		if err != nil {
			return nil, fmt.Errorf("item %q: %w", item.ID, err)
		}
		if dim == 0 {
			dim = len(item.Vector)
		} else if len(item.Vector) != dim {
			return nil, fmt.Errorf("item %q: %w: got %d, want %d", item.ID, ErrDimensionMismatch, len(item.Vector), dim)
		}
		normalized[i] = nv
	}
	return normalized, nil
}

// validateUniqueIDs enforces that every item has a non-empty ID and that no ID
// repeats — the ID guarantees shared by all batch helpers. Unlike
// normalizeItems it does not inspect vectors, so metric-generic helpers such as
// [ClusterByDistance] can validate IDs without assuming items carry embeddings.
func validateUniqueIDs(items []Item) error {
	seen := make(map[string]struct{}, len(items))
	for _, item := range items {
		if item.ID == "" {
			return ErrEmptyID
		}
		if _, ok := seen[item.ID]; ok {
			return fmt.Errorf("%w: %q", ErrDuplicateID, item.ID)
		}
		seen[item.ID] = struct{}{}
	}
	return nil
}

// validateThreshold rejects thresholds that are NaN or outside the cosine
// range [-1, 1].
func validateThreshold(threshold float64) error {
	if math.IsNaN(threshold) || threshold < -1 || threshold > 1 {
		return fmt.Errorf("%w: %v", ErrInvalidThreshold, threshold)
	}
	return nil
}

// copyItem returns a deep copy of item so stored and returned data cannot be
// mutated through a shared slice or map reference.
func copyItem(item Item) Item {
	return Item{
		ID:       item.ID,
		Vector:   slices.Clone(item.Vector),
		Metadata: maps.Clone(item.Metadata),
	}
}

// orderPair returns a and b ordered so the first has the smaller ID, giving
// deterministic pair output regardless of input order.
func orderPair(a, b Item) (low, high Item) {
	if a.ID <= b.ID {
		return a, b
	}
	return b, a
}
