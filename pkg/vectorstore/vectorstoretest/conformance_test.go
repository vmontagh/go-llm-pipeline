package vectorstoretest_test

import (
	"testing"

	"github.com/vmontagh/go-llm-pipeline/pkg/vectorstore"
	"github.com/vmontagh/go-llm-pipeline/pkg/vectorstore/vectorstoretest"
)

const presizedCapacity = 64

func TestRunStoreConformance(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		opts []vectorstore.MemoryStoreOption
	}{
		{name: "default memory store"},
		{name: "presized memory store", opts: []vectorstore.MemoryStoreOption{vectorstore.WithInitialCapacity(presizedCapacity)}},
		{name: "negative capacity is ignored", opts: []vectorstore.MemoryStoreOption{vectorstore.WithInitialCapacity(-1)}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			vectorstoretest.RunStoreConformance(t, func(testing.TB) vectorstoretest.Store {
				return vectorstore.NewMemoryStore(tc.opts...)
			})
		})
	}
}
