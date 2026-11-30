package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"

	"github.com/cenkalti/backoff/v4"

	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
	"github.com/vmontagh/go-llm-pipeline/pkg/provider/internal/embedding"
)

// DefaultEmbeddingModel is a small, inexpensive OpenAI embedding model.
const DefaultEmbeddingModel = "text-embedding-3-small"

const (
	embeddingsPath       = "/embeddings"
	embedTraceRegionName = "Embed_OpenAI"
)

type embeddingsRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

// embeddingsResponse holds one embedding per input; Index is the input's
// position, as the API does not promise order.
type embeddingsResponse struct {
	Data []struct {
		Index     int       `json:"index"`
		Embedding []float64 `json:"embedding"`
	} `json:"data"`
}

// Embedder produces embedding vectors with the OpenAI embeddings API,
// rotating over its API keys like the chat provider. It has the same methods
// as ollama.Embedder. It is safe for concurrent use.
type Embedder struct {
	t       *transport
	retrier *embedding.Retrier
}

// NewEmbedder returns an Embedder for model that rotates over apiKeys. It
// accepts the same options as NewProvider; WithModel and WithResponseSchema
// are ignored.
func NewEmbedder(apiKeys []string, model string, opts ...ProviderOption) *Embedder {
	t, _ := NewProvider(apiKeys, opts...).(*transport) //nolint:errcheck // NewProvider always returns *transport.
	t.model = model
	return &Embedder{t: t, retrier: &embedding.Retrier{
		Keys:          t.apiKeys,
		Classifier:    t,
		MaxRetries:    embedding.DefaultMaxRetries,
		BaseBackoff:   embedding.DefaultBaseBackoff,
		MaxBackoff:    embedding.DefaultMaxBackoff,
		QuotaCooldown: embedding.DefaultQuotaCooldown,
	}}
}

// Model returns the embedding model.
func (e *Embedder) Model() string { return e.t.model }

// Embed returns the embedding vector of input.
func (e *Embedder) Embed(ctx context.Context, input string) ([]float64, error) {
	embs, err := e.EmbedBatch(ctx, []string{input})
	if err != nil {
		return nil, fmt.Errorf("embedding one input: %w", err)
	}
	return embs[0], nil
}

// EmbedBatch returns the embedding vectors of inputs in one request, in input
// order. All vectors have the same dimension.
func (e *Embedder) EmbedBatch(ctx context.Context, inputs []string) ([][]float64, error) {
	if err := embedding.Validate(e.t.model, inputs); err != nil {
		return nil, fmt.Errorf("validating openai embedding request: %w", err)
	}
	// The region starts now and ends when EmbedBatch returns.
	region := e.t.tracer.StartRegion(ctx, embedTraceRegionName)
	defer region.End()
	embs, err := e.retrier.Do(ctx, len(inputs), func(ctx context.Context, lease *provpkg.Lease[string]) ([][]float64, provpkg.CallResult) {
		return e.call(ctx, lease, inputs)
	})
	if err != nil {
		return nil, fmt.Errorf("embedding with openai: %w", err)
	}
	return embs, nil
}

// call sends one embeddings request.
func (e *Embedder) call(ctx context.Context, lease *provpkg.Lease[string], inputs []string) ([][]float64, provpkg.CallResult) {
	body, failed := e.t.send(ctx, lease, embeddingsPath, embeddingsRequest{Model: e.t.model, Input: inputs})
	if body == nil {
		return nil, failed
	}
	defer e.t.closeBody(body)
	data, err := io.ReadAll(body)
	if err != nil {
		return nil, readFailure(0, nil, err)
	}
	var resp embeddingsResponse
	if err := json.Unmarshal(data, &resp); err != nil {
		return nil, invalidResponse(fmt.Errorf("%w: unmarshaling embeddings: %w", provpkg.ErrInvalidResponsePart, err))
	}
	out := make([][]float64, len(resp.Data))
	for _, d := range resp.Data {
		if d.Index < 0 || d.Index >= len(out) || out[d.Index] != nil {
			return nil, invalidResponse(fmt.Errorf("%w: embedding index %d out of range or repeated", provpkg.ErrInvalidResponsePart, d.Index))
		}
		out[d.Index] = d.Embedding
	}
	return out, provpkg.CallResult{Outcome: provpkg.OutcomeSuccess}
}

func invalidResponse(err error) provpkg.CallResult {
	return provpkg.CallResult{Outcome: provpkg.OutcomeTerminal, Err: backoff.Permanent(err)}
}
