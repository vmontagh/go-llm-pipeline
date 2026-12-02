package integtest

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"sync"
	"testing/fstest"

	"github.com/cucumber/godog"
	gocmp "github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/vmontagh/go-llm-pipeline/pkg/promptregistry"
	"github.com/vmontagh/go-llm-pipeline/pkg/retrieval"
)

const (
	ragTemplate = "rag"
	ragVersion  = "v1"
)

// ragTemplates holds the prompt Augment renders in the retrieval scenario.
var ragTemplates = fstest.MapFS{
	ragTemplate + "/" + ragVersion + ".tmpl": {
		Data: []byte("Context:\n{{range .Docs}}- {{.Doc.Text}}\n{{end}}Question: {{.Query}}"),
	},
}

// requestLog records each request body before passing the request on. Replay
// matches on the URL path only, so the steps check the bodies themselves.
type requestLog struct {
	base   http.RoundTripper
	mu     sync.Mutex
	bodies [][]byte
}

// RoundTrip implements http.RoundTripper.
func (l *requestLog) RoundTrip(req *http.Request) (*http.Response, error) {
	var body []byte
	if req.Body != nil {
		var err error
		body, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, fmt.Errorf("reading request body: %w", err)
		}
		if err := req.Body.Close(); err != nil {
			return nil, fmt.Errorf("closing request body: %w", err)
		}
		req = req.Clone(req.Context())
		req.Body = io.NopCloser(bytes.NewReader(body))
	}
	l.mu.Lock()
	l.bodies = append(l.bodies, body)
	l.mu.Unlock()
	resp, err := l.base.RoundTrip(req)
	if err != nil {
		return nil, fmt.Errorf("logging transport: %w", err)
	}
	return resp, nil
}

// take returns the bodies logged since the last call.
func (l *requestLog) take() [][]byte {
	l.mu.Lock()
	defer l.mu.Unlock()
	bodies := l.bodies
	l.bodies = nil
	return bodies
}

// embedRequest is the part of an Ollama /api/embed body the steps check.
type embedRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

// checkSent requires the embedder to have sent exactly one request per want
// entry since the last check, with the scenario's model and those inputs.
func (w *embedWorld) checkSent(want ...[]string) error {
	var got []embedRequest
	for _, body := range w.requests.take() {
		var req embedRequest
		if err := json.Unmarshal(body, &req); err != nil {
			return fmt.Errorf("decoding embed request: %w", err)
		}
		got = append(got, req)
	}
	wantReqs := make([]embedRequest, len(want))
	for i, input := range want {
		wantReqs[i] = embedRequest{Model: w.model, Input: input}
	}
	if diff := gocmp.Diff(wantReqs, got); diff != "" {
		return fmt.Errorf("%w: embed requests (-want +got):\n%s", errResultMismatch, diff)
	}
	return nil
}

func (w *embedWorld) documentsWereIndexed(ctx context.Context, table *godog.Table) error {
	ids, texts, err := parseTextsTable(table)
	if err != nil {
		return fmt.Errorf("parsing documents table: %w", err)
	}
	docs := make([]retrieval.Doc, len(ids))
	for i, id := range ids {
		docs[i] = retrieval.Doc{ID: id, Text: texts[i]}
	}
	w.retriever = retrieval.New(w.embedder, w.store)
	if err := w.retriever.Index(ctx, docs); err != nil {
		return fmt.Errorf("indexing documents: %w", err)
	}
	return w.checkSent(slices.Clone(texts))
}

// onlyDocumentsScoringAtLeastAreKept replaces the retriever with one over the
// same, already indexed store that drops hits below the minimum score.
func (w *embedWorld) onlyDocumentsScoringAtLeastAreKept(minText string) error {
	minScore, err := parseThreshold(minText)
	if err != nil {
		return fmt.Errorf("reading minimum score: %w", err)
	}
	w.retriever = retrieval.New(w.embedder, w.store, retrieval.WithMinScore(minScore))
	return nil
}

func (w *embedWorld) iRetrieve(ctx context.Context, k int, query string) error {
	hits, err := w.retriever.Retrieve(ctx, query, k)
	if err != nil {
		return fmt.Errorf("retrieving %q: %w", query, err)
	}
	w.hits = hits
	return w.checkSent([]string{query})
}

func (w *embedWorld) iAugment(ctx context.Context, k int, query string) error {
	registry, err := promptregistry.New(ragTemplates)
	if err != nil {
		return fmt.Errorf("loading prompt templates: %w", err)
	}
	tmpl := retrieval.Template{Renderer: registry, Name: ragTemplate, Version: ragVersion}
	prompt, err := w.retriever.Augment(ctx, tmpl, query, k)
	if err != nil {
		return fmt.Errorf("augmenting %q: %w", query, err)
	}
	w.prompt = prompt
	return w.checkSent([]string{query})
}

func (w *embedWorld) retrievedIDsShouldBe(table *godog.Table) error {
	rows, err := parseColumns(table, "id")
	if err != nil {
		return fmt.Errorf("reading expected ids: %w", err)
	}
	want := make([]string, len(rows))
	for i, row := range rows {
		want[i] = row[0]
	}
	return w.checkRetrievedIDs(want)
}

func (w *embedWorld) noDocumentsShouldBeRetrieved() error {
	return w.checkRetrievedIDs(nil)
}

func (w *embedWorld) checkRetrievedIDs(want []string) error {
	got := make([]string, 0, len(w.hits))
	for _, h := range w.hits {
		got = append(got, h.Doc.ID)
	}
	if diff := gocmp.Diff(want, got, cmpopts.EquateEmpty()); diff != "" {
		return fmt.Errorf("%w: retrieved ids (-want +got):\n%s", errResultMismatch, diff)
	}
	return nil
}

func (w *embedWorld) promptShouldBe(want *godog.DocString) error {
	if diff := gocmp.Diff(want.Content, w.prompt); diff != "" {
		return fmt.Errorf("%w: prompt (-want +got):\n%s", errResultMismatch, diff)
	}
	return nil
}
