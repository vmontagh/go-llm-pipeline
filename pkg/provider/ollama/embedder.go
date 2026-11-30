package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/vmontagh/go-llm-pipeline/pkg/httputil"
	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
	"github.com/vmontagh/go-llm-pipeline/pkg/provider/internal/embedding"
	"github.com/vmontagh/go-llm-pipeline/pkg/trace"
)

const embedEndpoint = "/api/embed"
const embedRegionName = "Embed_Ollama"

const (
	defaultEmbedMaxRetries  = 2
	defaultEmbedBaseBackoff = 200 * time.Millisecond
	defaultEmbedMaxBackoff  = 5 * time.Second
)

// Sentinel errors returned by the Embedder. They are the shared provider
// sentinels, so errors.Is works the same for every embedder.
var (
	// ErrEmptyInput is returned when an input string is empty or a batch has
	// no inputs.
	ErrEmptyInput = provpkg.ErrEmptyInput
	// ErrEmptyModel is returned when the embedder was constructed without a
	// model name.
	ErrEmptyModel = provpkg.ErrEmptyModel
	// ErrDimensionMismatch is returned when a batch response contains
	// embeddings of differing lengths.
	ErrDimensionMismatch = provpkg.ErrDimensionMismatch
)

// embedRequest is the JSON body sent to Ollama's /api/embed endpoint. Input is
// a string for a single embedding or a []string for native batch embedding.
type embedRequest struct {
	Model string `json:"model"`
	Input any    `json:"input"`
}

// embedResponse is the JSON body returned by /api/embed. Embeddings is aligned
// positionally with the request inputs.
type embedResponse struct {
	Embeddings [][]float64 `json:"embeddings"`
}

// Embedder produces embedding vectors from a locally running Ollama instance
// via the /api/embed endpoint. It returns plain [][]float64 / []float64 so it
// stays decoupled from any vector store; callers convert the result into their
// own vector type (for example vectorstore.Vector, which is defined as
// []float64) for free.
//
// An Embedder is safe for concurrent use by multiple goroutines.
type Embedder struct {
	host    string
	model   string
	client  *http.Client
	logger  *slog.Logger
	tracer  Tracer
	retrier *embedding.Retrier
}

// noKey fills the retrier's one-slot key pool, as Ollama needs no API key.
const noKey = ""

// NewEmbedder returns an Embedder targeting the Ollama server at host using the
// given embedding model. It accepts the same options as NewProvider; the
// HTTP client, logger, tracer, timeout, and retry budget are honored, while
// generation-only options (num_ctx, num_predict, response schema, keep-alive)
// are ignored.
func NewEmbedder(host, model string, opts ...ProviderOption) *Embedder {
	cfg := providerConfig{
		maxRetries:       defaultEmbedMaxRetries,
		retryBaseBackoff: defaultEmbedBaseBackoff,
		retryMaxBackoff:  defaultEmbedMaxBackoff,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.logger == nil {
		cfg.logger = slog.New(slog.DiscardHandler)
	}
	if cfg.tracer == nil {
		cfg.tracer = trace.NewNoOpTracer()
	}
	client := httputil.SameOriginClient(cfg.client, cfg.httpTimeout)
	maxRetries := cfg.maxRetries
	if maxRetries < 0 {
		maxRetries = 0
	}
	baseBackoff := cfg.retryBaseBackoff
	if baseBackoff <= 0 {
		baseBackoff = defaultEmbedBaseBackoff
	}
	// Clamp the base to the cap so even the first retry honors maxDelay; a
	// longer server-provided Retry-After can still override it per attempt.
	if cfg.retryMaxBackoff > 0 && baseBackoff > cfg.retryMaxBackoff {
		baseBackoff = cfg.retryMaxBackoff
	}
	return &Embedder{
		host:   host,
		model:  model,
		client: client,
		logger: cfg.logger,
		tracer: cfg.tracer,
		retrier: &embedding.Retrier{
			Keys:          provpkg.NewKeyPool([]string{noKey}),
			Classifier:    embedClassifier{},
			MaxRetries:    maxRetries,
			BaseBackoff:   baseBackoff,
			MaxBackoff:    cfg.retryMaxBackoff,
			QuotaCooldown: embedding.DefaultQuotaCooldown,
		},
	}
}

// Model returns the embedding model this Embedder was constructed with.
func (e *Embedder) Model() string { return e.model }

// Embed returns the embedding vector for a single input string.
func (e *Embedder) Embed(ctx context.Context, input string) ([]float64, error) {
	if err := embedding.Validate(e.model, []string{input}); err != nil {
		return nil, fmt.Errorf("validating ollama embedding request: %w", err)
	}
	embs, err := e.embed(ctx, input, 1)
	if err != nil {
		return nil, fmt.Errorf("embedding with ollama: %w", err)
	}
	return embs[0], nil
}

// EmbedBatch returns embedding vectors for inputs in a single round-trip,
// positionally aligned with inputs. All returned vectors share the same
// dimension; a batch that returns mismatched dimensions yields
// ErrDimensionMismatch.
func (e *Embedder) EmbedBatch(ctx context.Context, inputs []string) ([][]float64, error) {
	if err := embedding.Validate(e.model, inputs); err != nil {
		return nil, fmt.Errorf("validating ollama embedding request: %w", err)
	}
	embs, err := e.embed(ctx, inputs, len(inputs))
	if err != nil {
		return nil, fmt.Errorf("embedding with ollama: %w", err)
	}
	return embs, nil
}

// embed sends the request with the shared retrier and checks that the
// response holds wantN embeddings of one dimension.
func (e *Embedder) embed(ctx context.Context, input any, wantN int) ([][]float64, error) {
	// The region starts now and ends when embed returns.
	region := e.tracer.StartRegion(ctx, embedRegionName)
	defer region.End()
	embs, err := e.retrier.Do(ctx, wantN, func(ctx context.Context, _ *provpkg.Lease[string]) ([][]float64, provpkg.CallResult) {
		return e.doEmbed(ctx, input)
	})
	if err != nil {
		return nil, fmt.Errorf("retrying embed request: %w", err)
	}
	return embs, nil
}

// embedClassifier sorts failed embed requests by HTTP status.
type embedClassifier struct{}

func (embedClassifier) ClassifyError(in provpkg.ClassifyInput, _ provpkg.RetryContext) provpkg.ErrorTier {
	return classifyTier(in.StatusCode, in.Err)
}

func (embedClassifier) EnrichError(_ provpkg.ErrorTier, rawErr error, _ []byte) error { return rawErr }

// doEmbed sends one embed request. A failure without a response, or with an
// unreadable one, is retried like a server error.
func (e *Embedder) doEmbed(ctx context.Context, input any) ([][]float64, provpkg.CallResult) {
	res, err := doJSONPost(ctx, jsonPostRequest{
		client: e.client,
		logger: e.logger,
		host:   e.host,
		path:   embedEndpoint,
		body:   embedRequest{Model: e.model, Input: input},
	})
	if err != nil {
		if errors.Is(err, errRequestNotSent) {
			return nil, provpkg.CallResult{Outcome: provpkg.OutcomeTerminal, Err: err}
		}
		return nil, provpkg.CallResult{Outcome: provpkg.OutcomeProviderError, RetryAfter: res.retryAfter, Err: fmt.Errorf("embed: %w", err)}
	}
	if res.statusCode != http.StatusOK {
		return nil, provpkg.CallResult{
			Outcome:    provpkg.OutcomeProviderError,
			StatusCode: res.statusCode,
			RetryAfter: res.retryAfter,
			Err:        fmt.Errorf("%w: %d %s", provpkg.ErrUnexpectedStatus, res.statusCode, strings.TrimSpace(string(res.body))),
		}
	}
	var er embedResponse
	if err := json.Unmarshal(res.body, &er); err != nil {
		return nil, provpkg.CallResult{Outcome: provpkg.OutcomeTerminal, Err: fmt.Errorf("%w: parsing embed response: %w", provpkg.ErrInvalidResponsePart, err)}
	}
	return er.Embeddings, provpkg.CallResult{Outcome: provpkg.OutcomeSuccess}
}
