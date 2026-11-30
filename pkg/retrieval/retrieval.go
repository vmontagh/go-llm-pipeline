// Package retrieval is a small retrieval-augmented generation (RAG) helper: it
// embeds and indexes documents, retrieves the ones closest to a query, and
// renders them into a promptregistry template.
//
// It is experimental and may change between minor releases.
package retrieval

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"

	"golang.org/x/sync/errgroup"

	"github.com/vmontagh/go-llm-pipeline/pkg/promptregistry"
	"github.com/vmontagh/go-llm-pipeline/pkg/vectorstore"
)

// TextKey is the item metadata key holding a document's text, so Retrieve can
// return the text without a second lookup. Doc.Metadata must not use it.
const TextKey = "retrieval.text"

const (
	defaultBatchSize   = 64
	defaultConcurrency = 1
)

// Sentinel errors returned by Retriever.
var (
	// ErrReservedKey reports a Doc whose Metadata uses TextKey.
	ErrReservedKey = errors.New("metadata uses the reserved text key")
	// ErrEmbeddingCount reports an embedder that returned a different number of
	// vectors than it was given texts.
	ErrEmbeddingCount = errors.New("embedder returned the wrong number of vectors")
)

// Embedder turns texts into vectors, one per input in order. The Ollama,
// OpenAI and Gemini embedders implement it.
type Embedder interface {
	EmbedBatch(ctx context.Context, inputs []string) ([][]float64, error)
}

// Store indexes and searches vectors. vectorstore.MemoryStore and
// sqlitestore.Store implement it.
type Store interface {
	AddBatch(ctx context.Context, items []vectorstore.Item) error
	Nearest(ctx context.Context, vector vectorstore.Vector, limit int, opts ...vectorstore.NearestOption) ([]vectorstore.Neighbor, error)
}

// Renderer renders a versioned prompt template. *promptregistry.Registry
// implements it.
type Renderer interface {
	Render(ctx context.Context, name, version string, data any, opts ...promptregistry.RenderOption) (string, error)
}

// Template names the prompt template Augment renders.
type Template struct {
	Renderer Renderer
	Name     string
	Version  string
}

// Doc is a document to index, or one that was retrieved.
type Doc struct {
	// ID is the stable, unique identifier; indexing an existing ID replaces it.
	ID string
	// Text is what gets embedded and later placed in prompts.
	Text string
	// Metadata is optional caller data, usable in vectorstore.WithMetadata
	// filters.
	Metadata map[string]string
}

// Hit is a retrieved document and its cosine similarity to the query.
type Hit struct {
	Doc   Doc
	Score float64
}

// PromptData is the data Augment passes to the template.
type PromptData struct {
	Query string
	Docs  []Hit
}

// Option configures a Retriever.
type Option func(*Retriever)

// WithBatchSize sets how many texts go into one embedder call. Non-positive
// values keep the default of 64.
func WithBatchSize(n int) Option {
	return func(r *Retriever) {
		if n > 0 {
			r.batchSize = n
		}
	}
}

// WithConcurrency sets how many batches Index embeds at once. Non-positive
// values keep the default of 1, since embedders already pace their own calls.
func WithConcurrency(n int) Option {
	return func(r *Retriever) {
		if n > 0 {
			r.concurrency = n
		}
	}
}

// WithMinScore drops retrieved documents scoring below minScore.
func WithMinScore(minScore float64) Option {
	return func(r *Retriever) {
		r.minScore = minScore
		r.hasMinScore = true
	}
}

// Retriever indexes documents into a Store and retrieves them by query.
type Retriever struct {
	embedder    Embedder
	store       Store
	batchSize   int
	concurrency int
	minScore    float64
	hasMinScore bool
}

// New returns a Retriever over embedder and store.
func New(embedder Embedder, store Store, opts ...Option) *Retriever {
	r := &Retriever{
		embedder:    embedder,
		store:       store,
		batchSize:   defaultBatchSize,
		concurrency: defaultConcurrency,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(r)
		}
	}
	return r
}

// Index embeds docs in batches and adds them to the store. When an ID repeats,
// the last doc with that ID wins. It stops at the first failing batch; batches
// already added stay in the store.
func (r *Retriever) Index(ctx context.Context, docs []Doc) error {
	for _, d := range docs {
		if _, ok := d.Metadata[TextKey]; ok {
			return fmt.Errorf("indexing %q: %w: %q", d.ID, ErrReservedKey, TextKey)
		}
	}
	g, ctx := errgroup.WithContext(ctx)
	g.SetLimit(r.concurrency)
	for batch := range slices.Chunk(lastByID(docs), r.batchSize) {
		g.Go(func() error {
			// A batch may start after another failed and canceled ctx.
			if err := ctx.Err(); err != nil {
				return fmt.Errorf("indexing batch starting at %q: %w", batch[0].ID, err)
			}
			return r.indexBatch(ctx, batch)
		})
	}
	if err := g.Wait(); err != nil {
		return fmt.Errorf("indexing documents: %w", err)
	}
	return nil
}

// lastByID keeps only the last doc for each ID, so concurrent batches cannot
// race to decide which version is stored.
func lastByID(docs []Doc) []Doc {
	last := make(map[string]int, len(docs))
	for i, d := range docs {
		last[d.ID] = i
	}
	if len(last) == len(docs) {
		return docs
	}
	kept := make([]Doc, 0, len(last))
	for i, d := range docs {
		if last[d.ID] == i {
			kept = append(kept, d)
		}
	}
	return kept
}

func (r *Retriever) indexBatch(ctx context.Context, docs []Doc) error {
	texts := make([]string, len(docs))
	for i, d := range docs {
		texts[i] = d.Text
	}
	vectors, err := r.embed(ctx, texts)
	if err != nil {
		return fmt.Errorf("batch starting at %q: %w", docs[0].ID, err)
	}
	items := make([]vectorstore.Item, len(docs))
	for i, d := range docs {
		meta := maps.Clone(d.Metadata)
		if meta == nil {
			meta = make(map[string]string, 1)
		}
		meta[TextKey] = d.Text
		items[i] = vectorstore.Item{ID: d.ID, Vector: vectors[i], Metadata: meta}
	}
	if err := r.store.AddBatch(ctx, items); err != nil {
		return fmt.Errorf("adding batch starting at %q: %w", docs[0].ID, err)
	}
	return nil
}

// Retrieve returns up to k documents closest to query, best first, dropping
// any below the minimum score. opts narrow the search, for example with
// vectorstore.WithMetadata. It returns vectorstore.ErrInvalidLimit when k is
// not positive.
func (r *Retriever) Retrieve(ctx context.Context, query string, k int, opts ...vectorstore.NearestOption) ([]Hit, error) {
	// Checked here so a bad k does not cost an embedder call.
	if k <= 0 {
		return nil, fmt.Errorf("retrieving: %w: %d", vectorstore.ErrInvalidLimit, k)
	}
	vectors, err := r.embed(ctx, []string{query})
	if err != nil {
		return nil, fmt.Errorf("retrieving: %w", err)
	}
	neighbors, err := r.store.Nearest(ctx, vectors[0], k, opts...)
	if err != nil {
		return nil, fmt.Errorf("retrieving: %w", err)
	}
	var hits []Hit
	for _, n := range neighbors {
		if r.hasMinScore && n.Score < r.minScore {
			continue
		}
		hits = append(hits, Hit{Doc: docFromItem(n.Item), Score: n.Score})
	}
	return hits, nil
}

// AugmentOption configures Augment.
type AugmentOption func(*augmentConfig)

type augmentConfig struct {
	budget  int
	nearest []vectorstore.NearestOption
}

// WithBudget caps the total bytes of document text placed in the prompt.
// Non-positive values mean no cap.
func WithBudget(maxBytes int) AugmentOption {
	return func(c *augmentConfig) { c.budget = maxBytes }
}

// WithNearest passes search options, such as vectorstore.WithMetadata, to
// Retrieve.
func WithNearest(opts ...vectorstore.NearestOption) AugmentOption {
	return func(c *augmentConfig) { c.nearest = append(c.nearest, opts...) }
}

// Augment retrieves up to k documents for query and renders tmpl with
// PromptData.
//
// Docs are ordered by descending score, then ID, so the same index always
// gives the same prompt. A doc whose text repeats a better-scoring one is
// dropped, and docs are kept in order until the next would exceed the budget.
func (r *Retriever) Augment(ctx context.Context, tmpl Template, query string, k int, opts ...AugmentOption) (string, error) {
	var cfg augmentConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	hits, err := r.Retrieve(ctx, query, k, cfg.nearest...)
	if err != nil {
		return "", fmt.Errorf("augmenting %s@%s: %w", tmpl.Name, tmpl.Version, err)
	}
	data := PromptData{Query: query, Docs: selectContext(hits, cfg.budget)}
	out, err := tmpl.Renderer.Render(ctx, tmpl.Name, tmpl.Version, data)
	if err != nil {
		return "", fmt.Errorf("augmenting %s@%s: %w", tmpl.Name, tmpl.Version, err)
	}
	return out, nil
}

// selectContext orders hits deterministically, drops repeated texts and keeps
// the leading hits whose texts fit in budget bytes.
func selectContext(hits []Hit, budget int) []Hit {
	sorted := slices.Clone(hits)
	slices.SortFunc(sorted, func(a, b Hit) int {
		return cmp.Or(cmp.Compare(b.Score, a.Score), cmp.Compare(a.Doc.ID, b.Doc.ID))
	})
	seen := make(map[string]bool, len(sorted))
	var kept []Hit
	used := 0
	for _, h := range sorted {
		if seen[h.Doc.Text] {
			continue
		}
		if budget > 0 && used+len(h.Doc.Text) > budget {
			break
		}
		seen[h.Doc.Text] = true
		used += len(h.Doc.Text)
		kept = append(kept, h)
	}
	return kept
}

func (r *Retriever) embed(ctx context.Context, texts []string) ([]vectorstore.Vector, error) {
	raw, err := r.embedder.EmbedBatch(ctx, texts)
	if err != nil {
		return nil, fmt.Errorf("embedding %d texts: %w", len(texts), err)
	}
	if len(raw) != len(texts) {
		return nil, fmt.Errorf("embedding %d texts: %w: got %d", len(texts), ErrEmbeddingCount, len(raw))
	}
	vectors := make([]vectorstore.Vector, len(raw))
	for i, v := range raw {
		vectors[i] = v
	}
	return vectors, nil
}

func docFromItem(item vectorstore.Item) Doc {
	meta := maps.Clone(item.Metadata)
	text := meta[TextKey]
	delete(meta, TextKey)
	if len(meta) == 0 {
		meta = nil
	}
	return Doc{ID: item.ID, Text: text, Metadata: meta}
}
