package gemini

import (
	"context"
	"encoding/json"
	"fmt"
	"io"

	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
	"github.com/vmontagh/go-llm-pipeline/pkg/provider/internal/embedding"
)

// DefaultEmbeddingModel is Gemini's text embedding model.
const DefaultEmbeddingModel = "gemini-embedding-001"

const (
	batchEmbedMethod     = ":batchEmbedContents"
	embedTraceRegionName = "Embed_Gemini"
)

type batchEmbedRequest struct {
	Requests []embedContentRequest `json:"requests"`
}

type embedContentRequest struct {
	Model   string  `json:"model"`
	Content content `json:"content"`
}

// batchEmbedResponse holds one embedding per request, in request order.
type batchEmbedResponse struct {
	Embeddings []struct {
		Values []float64 `json:"values"`
	} `json:"embeddings"`
}

// Embedder produces embedding vectors with the Gemini batchEmbedContents API,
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
		return nil, fmt.Errorf("validating gemini embedding request: %w", err)
	}
	// The region starts now and ends when EmbedBatch returns.
	region := e.t.tracer.StartRegion(ctx, embedTraceRegionName)
	defer region.End()
	embs, err := e.retrier.Do(ctx, len(inputs), func(ctx context.Context, lease *provpkg.Lease[string]) ([][]float64, provpkg.CallResult) {
		return e.call(ctx, lease, inputs)
	})
	if err != nil {
		return nil, fmt.Errorf("embedding with gemini: %w", err)
	}
	return embs, nil
}

// call sends one batchEmbedContents request.
func (e *Embedder) call(ctx context.Context, lease *provpkg.Lease[string], inputs []string) ([][]float64, provpkg.CallResult) {
	body, failed := e.t.send(ctx, lease, e.request(inputs), batchEmbedMethod)
	if body == nil {
		return nil, failed
	}
	defer e.t.closeBody(body)
	data, err := io.ReadAll(body)
	if err != nil {
		return nil, readFailure(0, nil, err)
	}
	var resp batchEmbedResponse
	if err := json.Unmarshal(data, &resp); err != nil {
		return nil, terminal(fmt.Errorf("%w: unmarshaling embeddings: %w", provpkg.ErrInvalidResponsePart, err))
	}
	out := make([][]float64, len(resp.Embeddings))
	for i, emb := range resp.Embeddings {
		out[i] = emb.Values
	}
	return out, provpkg.CallResult{Outcome: provpkg.OutcomeSuccess}
}

// request names the model in each item, as the API requires.
func (e *Embedder) request(inputs []string) batchEmbedRequest {
	name := resourceName(e.t.model)
	reqs := make([]embedContentRequest, len(inputs))
	for i, in := range inputs {
		reqs[i] = embedContentRequest{Model: name, Content: content{Parts: []part{{Text: &in}}}}
	}
	return batchEmbedRequest{Requests: reqs}
}
