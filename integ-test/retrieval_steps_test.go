package integtest

import (
	"context"
	"fmt"
	"testing/fstest"

	"github.com/cucumber/godog"
	gocmp "github.com/google/go-cmp/cmp"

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

func (w *embedWorld) iIndexDocumentsForRetrieval(ctx context.Context, table *godog.Table) error {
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
	return nil
}

func (w *embedWorld) retrievingReturns(ctx context.Context, k int, query string, table *godog.Table) error {
	rows, err := parseColumns(table, "id")
	if err != nil {
		return fmt.Errorf("reading expected ids: %w", err)
	}
	want := make([]string, len(rows))
	for i, row := range rows {
		want[i] = row[0]
	}

	hits, err := w.retriever.Retrieve(ctx, query, k)
	if err != nil {
		return fmt.Errorf("retrieving %q: %w", query, err)
	}

	got := make([]string, len(hits))
	for i, h := range hits {
		got[i] = h.Doc.ID
	}
	if diff := gocmp.Diff(want, got); diff != "" {
		return fmt.Errorf("%w: Retrieve(%q, %d) ids (-want +got):\n%s", errResultMismatch, query, k, diff)
	}
	return nil
}

func (w *embedWorld) augmentingRenders(ctx context.Context, k int, query string, want *godog.DocString) error {
	registry, err := promptregistry.New(ragTemplates)
	if err != nil {
		return fmt.Errorf("loading prompt templates: %w", err)
	}

	tmpl := retrieval.Template{Renderer: registry, Name: ragTemplate, Version: ragVersion}
	got, err := w.retriever.Augment(ctx, tmpl, query, k)
	if err != nil {
		return fmt.Errorf("augmenting %q: %w", query, err)
	}

	if diff := gocmp.Diff(want.Content, got); diff != "" {
		return fmt.Errorf("%w: Augment(%q, %d) (-want +got):\n%s", errResultMismatch, query, k, diff)
	}
	return nil
}
