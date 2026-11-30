package vectorstore_test

import (
	"bytes"
	"context"
	"fmt"
	"log"

	"github.com/vmontagh/go-llm-pipeline/pkg/vectorstore"
)

// ExampleMemoryStore shows the typical flow: the caller computes embeddings
// (here, precomputed vectors stand in for an embedding model) and stores them
// locally, then runs a nearest-neighbor query fully offline.
func ExampleMemoryStore() {
	store := vectorstore.NewMemoryStore()
	ctx := context.Background()

	docs := []vectorstore.Item{
		{ID: "cat", Vector: vectorstore.Vector{1, 0, 0}},
		{ID: "kitten", Vector: vectorstore.Vector{0.9, 0.1, 0}},
		{ID: "airplane", Vector: vectorstore.Vector{0, 0, 1}},
	}
	if err := store.AddBatch(ctx, docs); err != nil {
		log.Fatal(err)
	}

	neighbors, err := store.Nearest(ctx, vectorstore.Vector{1, 0, 0}, 2)
	if err != nil {
		log.Fatal(err)
	}
	for _, n := range neighbors {
		fmt.Printf("%s %.2f\n", n.Item.ID, n.Score)
	}
	// Output:
	// cat 1.00
	// kitten 0.99
}

// ExampleMemoryStore_WriteTo saves a store and loads it into another. A file
// or object-storage writer works the same way as the buffer here.
func ExampleMemoryStore_WriteTo() {
	ctx := context.Background()
	saved := vectorstore.NewMemoryStore()
	if err := saved.Add(ctx, vectorstore.Item{ID: "cat", Vector: vectorstore.Vector{1, 0}}); err != nil {
		log.Fatal(err)
	}

	var backup bytes.Buffer
	if _, err := saved.WriteTo(&backup); err != nil {
		log.Fatal(err)
	}
	loaded := vectorstore.NewMemoryStore()
	if _, err := loaded.ReadFrom(&backup); err != nil {
		log.Fatal(err)
	}

	fmt.Println(loaded.Len())
	// Output: 1
}

// ExampleFindDuplicates shows near-duplicate detection over a slice of items
// without needing a store.
func ExampleFindDuplicates() {
	items := []vectorstore.Item{
		{ID: "a", Vector: vectorstore.Vector{1, 0}},
		{ID: "b", Vector: vectorstore.Vector{1, 0}},
		{ID: "c", Vector: vectorstore.Vector{0, 1}},
	}
	dups, err := vectorstore.FindDuplicates(context.Background(), items, 0.95)
	if err != nil {
		log.Fatal(err)
	}
	for _, d := range dups {
		fmt.Printf("%s~%s %.2f\n", d.A.ID, d.B.ID, d.Score)
	}
	// Output:
	// a~b 1.00
}

// index is the part of a vector store this caller needs. Declaring it here, at
// the consumer, lets the caller switch between MemoryStore and
// sqlitestore.Store without the library exporting an interface.
type index interface {
	AddBatch(ctx context.Context, items []vectorstore.Item) error
	Nearest(ctx context.Context, vector vectorstore.Vector, limit int, opts ...vectorstore.NearestOption) ([]vectorstore.Neighbor, error)
}

// closest indexes items in idx and returns the ID of the item nearest query.
func closest(ctx context.Context, idx index, items []vectorstore.Item, query vectorstore.Vector) (string, error) {
	if err := idx.AddBatch(ctx, items); err != nil {
		return "", fmt.Errorf("indexing: %w", err)
	}
	neighbors, err := idx.Nearest(ctx, query, 1)
	if err != nil {
		return "", fmt.Errorf("searching: %w", err)
	}
	if len(neighbors) == 0 {
		return "", nil
	}
	return neighbors[0].Item.ID, nil
}

// Example_consumerInterface shows a caller declaring its own small interface,
// so any store that passes the vectorstoretest conformance suite fits it.
func Example_consumerInterface() {
	items := []vectorstore.Item{
		{ID: "beach", Vector: vectorstore.Vector{1, 0}},
		{ID: "forest", Vector: vectorstore.Vector{0, 1}},
	}
	id, err := closest(context.Background(), vectorstore.NewMemoryStore(), items, vectorstore.Vector{0.9, 0.1})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(id)
	// Output:
	// beach
}
