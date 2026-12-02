package retrieval_test

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"testing/fstest"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/vmontagh/go-llm-pipeline/pkg/promptregistry"
	"github.com/vmontagh/go-llm-pipeline/pkg/retrieval"
	"github.com/vmontagh/go-llm-pipeline/pkg/vectorstore"
)

const (
	query       = "query"
	scoreTol    = 1e-9
	diagonal    = 0.7071067811865476 // cos(45°)
	templateDir = "context"
	templateVer = "v1"
	augmentK    = 5
	// embedDelay is the fake embedder's call time; synctest makes it instant.
	embedDelay = time.Millisecond
)

var (
	errUnknownText = errors.New("unknown text")
	errEmbed       = errors.New("embed failed")
	errAdd         = errors.New("add failed")
	errNearest     = errors.New("nearest failed")
)

// vectors maps each text the fake embedder knows to its 2-D embedding; the
// query points along the x axis.
var vectors = map[string][]float64{
	query:    {1, 0},
	"apple":  {1, 0},
	"banana": {1, 1},
	"cherry": {0, 1},
	"durian": {2, 2},
	"apple2": {1, 0},
}

// fakeEmbedder looks texts up in vectors, counting its calls and the most
// calls in flight at once. A delay keeps concurrent calls overlapping.
type fakeEmbedder struct {
	calls       atomic.Int32
	inFlight    atomic.Int32
	maxInFlight atomic.Int32
	delay       time.Duration
	err         error
	wrongCount  bool
}

func (f *fakeEmbedder) EmbedBatch(_ context.Context, inputs []string) ([][]float64, error) {
	f.calls.Add(1)
	n := f.inFlight.Add(1)
	defer f.inFlight.Add(-1)
	for {
		m := f.maxInFlight.Load()
		if n <= m || f.maxInFlight.CompareAndSwap(m, n) {
			break
		}
	}
	time.Sleep(f.delay)
	if f.err != nil {
		return nil, f.err
	}
	if f.wrongCount {
		return nil, nil
	}
	out := make([][]float64, len(inputs))
	for i, in := range inputs {
		v, ok := vectors[in]
		if !ok {
			return nil, errUnknownText
		}
		out[i] = v
	}
	return out, nil
}

// failingStore is a MemoryStore whose AddBatch and Nearest fail with addErr
// and nearestErr when set.
type failingStore struct {
	*vectorstore.MemoryStore
	addErr     error
	nearestErr error
}

func (s failingStore) Nearest(ctx context.Context, v vectorstore.Vector, limit int, opts ...vectorstore.NearestOption) ([]vectorstore.Neighbor, error) {
	if s.nearestErr != nil {
		return nil, s.nearestErr
	}
	return s.MemoryStore.Nearest(ctx, v, limit, opts...)
}

func (s failingStore) AddBatch(ctx context.Context, items []vectorstore.Item) error {
	if s.addErr != nil {
		return s.addErr
	}
	return s.MemoryStore.AddBatch(ctx, items)
}

var (
	apple  = retrieval.Doc{ID: "a", Text: "apple", Metadata: map[string]string{"kind": "fruit"}}
	banana = retrieval.Doc{ID: "b", Text: "banana"}
	cherry = retrieval.Doc{ID: "c", Text: "cherry", Metadata: map[string]string{"kind": "stone"}}
	durian = retrieval.Doc{ID: "d", Text: "durian"}
)

// setup holds what a test configures on the retriever and its dependencies.
type setup struct {
	docs       []retrieval.Doc
	opts       []retrieval.Option
	embedder   *fakeEmbedder
	addErr     error
	nearestErr error
}

// newRetriever indexes s.docs into a fresh store and returns the retriever,
// its embedder and the Index error.
func newRetriever(t *testing.T, s *setup) (*retrieval.Retriever, *fakeEmbedder, error) {
	t.Helper()
	e := s.embedder
	if e == nil {
		e = &fakeEmbedder{}
	}
	store := failingStore{MemoryStore: vectorstore.NewMemoryStore(), addErr: s.addErr, nearestErr: s.nearestErr}
	r := retrieval.New(e, store, s.opts...)
	err := r.Index(t.Context(), s.docs)
	return r, e, err
}

func TestRetrieve(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		setup   setup
		k       int
		filter  []vectorstore.NearestOption
		want    retrieveResult
		wantErr error
	}{
		{
			name:  "bestFirstWithMetadata",
			setup: setup{docs: []retrieval.Doc{cherry, apple, banana}},
			k:     2,
			want: retrieveResult{
				Hits:        []retrieval.Hit{{Doc: apple, Score: 1}, {Doc: banana, Score: diagonal}},
				EmbedCalls:  2,
				MaxInFlight: 1,
			},
		},
		{
			name:  "minScoreDropsWeakHits",
			setup: setup{docs: []retrieval.Doc{apple, banana, cherry}, opts: []retrieval.Option{retrieval.WithMinScore(0.9)}},
			k:     3,
			want:  retrieveResult{Hits: []retrieval.Hit{{Doc: apple, Score: 1}}, EmbedCalls: 2, MaxInFlight: 1},
		},
		{
			name:   "metadataFilter",
			setup:  setup{docs: []retrieval.Doc{apple, banana, cherry}},
			k:      3,
			filter: []vectorstore.NearestOption{vectorstore.WithMetadata(map[string]string{"kind": "stone"})},
			want:   retrieveResult{Hits: []retrieval.Hit{{Doc: cherry}}, EmbedCalls: 2, MaxInFlight: 1},
		},
		{
			name:  "batches",
			setup: setup{docs: []retrieval.Doc{apple, banana, cherry}, opts: []retrieval.Option{retrieval.WithBatchSize(2)}},
			k:     1,
			want:  retrieveResult{Hits: []retrieval.Hit{{Doc: apple, Score: 1}}, EmbedCalls: 3, MaxInFlight: 1},
		},
		{
			name: "concurrentBatches",
			setup: setup{
				docs:     []retrieval.Doc{apple, banana, cherry},
				opts:     []retrieval.Option{retrieval.WithBatchSize(1), retrieval.WithConcurrency(2)},
				embedder: &fakeEmbedder{delay: embedDelay},
			},
			k:    1,
			want: retrieveResult{Hits: []retrieval.Hit{{Doc: apple, Score: 1}}, EmbedCalls: 4, MaxInFlight: 2},
		},
		{
			name: "repeatedIDLastWins",
			setup: setup{
				docs:     []retrieval.Doc{{ID: "x", Text: "cherry"}, {ID: "x", Text: "apple"}},
				opts:     []retrieval.Option{retrieval.WithBatchSize(1), retrieval.WithConcurrency(2)},
				embedder: &fakeEmbedder{delay: embedDelay},
			},
			k:    1,
			want: retrieveResult{Hits: []retrieval.Hit{{Doc: retrieval.Doc{ID: "x", Text: "apple"}, Score: 1}}, EmbedCalls: 2, MaxInFlight: 1},
		},
		{
			name: "stopsAfterFailedBatch",
			setup: setup{
				docs:     []retrieval.Doc{apple, banana, cherry},
				opts:     []retrieval.Option{retrieval.WithBatchSize(1)},
				embedder: &fakeEmbedder{err: errEmbed},
			},
			k:       1,
			want:    retrieveResult{EmbedCalls: 1, MaxInFlight: 1},
			wantErr: errEmbed,
		},
		{
			name:  "nilOptionIgnored",
			setup: setup{docs: []retrieval.Doc{apple}, opts: []retrieval.Option{nil}},
			k:     1,
			want:  retrieveResult{Hits: []retrieval.Hit{{Doc: apple, Score: 1}}, EmbedCalls: 2, MaxInFlight: 1},
		},
		{
			name:    "reservedKey",
			setup:   setup{docs: []retrieval.Doc{{ID: "x", Text: "apple", Metadata: map[string]string{retrieval.TextKey: "x"}}}},
			k:       1,
			wantErr: retrieval.ErrReservedKey,
		},
		{
			name:    "embedError",
			setup:   setup{docs: []retrieval.Doc{apple}, embedder: &fakeEmbedder{err: errEmbed}},
			k:       1,
			want:    retrieveResult{EmbedCalls: 1, MaxInFlight: 1},
			wantErr: errEmbed,
		},
		{
			name:    "wrongVectorCount",
			setup:   setup{docs: []retrieval.Doc{apple}, embedder: &fakeEmbedder{wrongCount: true}},
			k:       1,
			want:    retrieveResult{EmbedCalls: 1, MaxInFlight: 1},
			wantErr: retrieval.ErrEmbeddingCount,
		},
		{
			name:    "addError",
			setup:   setup{docs: []retrieval.Doc{apple}, addErr: errAdd},
			k:       1,
			want:    retrieveResult{EmbedCalls: 1, MaxInFlight: 1},
			wantErr: errAdd,
		},
		{
			name:    "nearestError",
			setup:   setup{docs: []retrieval.Doc{apple}, nearestErr: errNearest},
			k:       1,
			want:    retrieveResult{EmbedCalls: 2, MaxInFlight: 1},
			wantErr: errNearest,
		},
		{
			name:    "invalidLimit",
			setup:   setup{docs: []retrieval.Doc{apple}},
			want:    retrieveResult{EmbedCalls: 1, MaxInFlight: 1},
			wantErr: vectorstore.ErrInvalidLimit,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got, err := runRetrieve(t, &tt.setup, tt.k, tt.filter)

			if diff := cmp.Diff(tt.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Fatalf("Index then Retrieve(k=%d) error mismatch (-want +got):\n%s", tt.k, diff)
			}
			if diff := cmp.Diff(tt.want, got, cmpopts.EquateApprox(0, scoreTol)); diff != "" {
				t.Errorf("Retrieve(k=%d) mismatch (-want +got):\n%s", tt.k, diff)
			}
		})
	}
}

// retrieveResult is what TestRetrieve compares after indexing and retrieving.
type retrieveResult struct {
	Hits        []retrieval.Hit
	EmbedCalls  int32
	MaxInFlight int32
}

// runRetrieve indexes s.docs and retrieves the k nearest to query inside a
// synctest bubble, so an embedder delay costs no real time.
func runRetrieve(t *testing.T, s *setup, k int, filter []vectorstore.NearestOption) (retrieveResult, error) {
	t.Helper()
	var got retrieveResult
	var err error
	synctest.Test(t, func(t *testing.T) {
		r, e, indexErr := newRetriever(t, s)
		if err = indexErr; err == nil {
			got.Hits, err = r.Retrieve(t.Context(), query, k, filter...)
		}
		got.EmbedCalls = e.calls.Load()
		got.MaxInFlight = e.maxInFlight.Load()
	})
	return got, err
}

func TestAugment(t *testing.T) {
	t.Parallel()
	registry, err := promptregistry.New(fstest.MapFS{
		templateDir + "/" + templateVer + ".tmpl": {
			Data: []byte("Q: {{.Query}}\n{{range .Docs}}- {{.Doc.ID}} {{.Doc.Text}}\n{{end}}"),
		},
	})
	if err != nil {
		t.Fatalf("promptregistry.New: %v", err)
	}
	appleCopy := retrieval.Doc{ID: "a2", Text: "apple"}
	tests := []struct {
		name     string
		setup    setup
		template string
		opts     []retrieval.AugmentOption
		want     string
		wantErr  error
	}{
		{
			name:  "tiesOrderedByID",
			setup: setup{docs: []retrieval.Doc{durian, cherry, banana}},
			want:  "Q: query\n- b banana\n- d durian\n- c cherry\n",
		},
		{
			name:  "repeatedTextDropped",
			setup: setup{docs: []retrieval.Doc{appleCopy, apple}},
			want:  "Q: query\n- a apple\n",
		},
		{
			name:  "budgetKeepsLeadingDocs",
			setup: setup{docs: []retrieval.Doc{apple, banana, cherry}},
			opts:  []retrieval.AugmentOption{retrieval.WithBudget(len("apple") + len("banana"))},
			want:  "Q: query\n- a apple\n- b banana\n",
		},
		{
			name:  "nearestFilter",
			setup: setup{docs: []retrieval.Doc{apple, banana, cherry}},
			opts:  []retrieval.AugmentOption{nil, retrieval.WithNearest(vectorstore.WithMetadata(map[string]string{"kind": "fruit"}))},
			want:  "Q: query\n- a apple\n",
		},
		{
			name:     "unknownTemplate",
			setup:    setup{docs: []retrieval.Doc{apple}},
			template: "missing",
			wantErr:  promptregistry.ErrTemplateNotFound,
		},
		{
			name:    "retrieveError",
			setup:   setup{embedder: &fakeEmbedder{err: errEmbed}},
			wantErr: errEmbed,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			r, _, err := newRetriever(t, &tt.setup)
			if err != nil {
				t.Fatalf("Index: %v", err)
			}
			tmpl := retrieval.Template{Renderer: registry, Name: templateDir, Version: templateVer}
			if tt.template != "" {
				tmpl.Name = tt.template
			}

			got, err := r.Augment(t.Context(), tmpl, query, augmentK, tt.opts...)

			if diff := cmp.Diff(tt.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Fatalf("Augment error mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("Augment mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
