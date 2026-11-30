package openai_test

import (
	stdcmp "cmp"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
	"github.com/vmontagh/go-llm-pipeline/pkg/provider/openai"
	"github.com/vmontagh/go-llm-pipeline/pkg/vcrtest"
)

const (
	testKey   = "test-key"
	testModel = "text-embedding-3-small"
)

// sentRequest is the last request the embedder sent and how many it sent.
type sentRequest struct {
	Calls int
	Path  string
	Auth  string
	Body  string
}

// replyingClient returns a client that answers every request with status
// and body, and records the requests in sent.
func replyingClient(t *testing.T, status int, body string, sent *sentRequest) *http.Client {
	t.Helper()
	return &http.Client{Transport: roundTripper(func(r *http.Request) (*http.Response, error) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body: %v", err)
		}
		*sent = sentRequest{Calls: sent.Calls + 1, Path: r.URL.Path, Auth: r.Header.Get("Authorization"), Body: string(b)}
		return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(body)), Header: http.Header{}}, nil
	})}
}

type roundTripper func(*http.Request) (*http.Response, error)

func (f roundTripper) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestEmbedderEmbedBatch(t *testing.T) {
	t.Parallel()
	const okBody = `{"data":[{"index":1,"embedding":[0,1]},{"index":0,"embedding":[1,0]}]}`
	wantSent := sentRequest{Calls: 1, Path: "/v1/embeddings", Auth: "Bearer " + testKey, Body: `{"model":"text-embedding-3-small","input":["a","b"]}`}
	type result struct {
		Embeddings [][]float64
		Sent       sentRequest
		Err        error
	}
	tests := []struct {
		name   string
		inputs []string
		status int
		body   string
		want   result
	}{
		{name: "vectors_in_input_order", body: okBody, want: result{Embeddings: [][]float64{{1, 0}, {0, 1}}, Sent: wantSent}},
		{name: "empty_input", inputs: []string{"a", ""}, want: result{Err: provpkg.ErrEmptyInput}},
		{name: "bad_request", status: http.StatusBadRequest, body: `{"error":{"message":"bad"}}`, want: result{Sent: wantSent, Err: provpkg.ErrUnexpectedStatus}},
		{
			name: "used_up_quota_is_not_retried", status: http.StatusTooManyRequests,
			body: `{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}`,
			want: result{Sent: wantSent, Err: provpkg.ErrQuotaExceeded},
		},
		{name: "malformed_json", body: `{"data":`, want: result{Sent: wantSent, Err: provpkg.ErrInvalidResponsePart}},
		{name: "index_out_of_range", body: `{"data":[{"index":0,"embedding":[1,0]},{"index":2,"embedding":[0,1]}]}`, want: result{Sent: wantSent, Err: provpkg.ErrInvalidResponsePart}},
		{name: "repeated_index", body: `{"data":[{"index":0,"embedding":[1,0]},{"index":0,"embedding":[0,1]}]}`, want: result{Sent: wantSent, Err: provpkg.ErrInvalidResponsePart}},
		{name: "missing_embedding", body: `{"data":[{"index":0,"embedding":[1,0]}]}`, want: result{Sent: wantSent, Err: provpkg.ErrInvalidResponsePart}},
		{name: "mixed_dimensions", body: `{"data":[{"index":0,"embedding":[1,0]},{"index":1,"embedding":[1]}]}`, want: result{Sent: wantSent, Err: provpkg.ErrDimensionMismatch}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var sent sentRequest
			inputs := tc.inputs
			if inputs == nil {
				inputs = []string{"a", "b"}
			}
			e := openai.NewEmbedder([]string{testKey}, testModel, openai.WithHTTPClient(replyingClient(t, stdcmp.Or(tc.status, http.StatusOK), tc.body, &sent)))

			embs, err := e.EmbedBatch(t.Context(), inputs)

			got := result{Embeddings: embs, Sent: sent, Err: err}
			if diff := cmp.Diff(tc.want, got, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("EmbedBatch(%q) mismatch (-want +got):\n%s", inputs, diff)
			}
		})
	}
}

// TestEmbedderReplay replays a stub-only cassette. Re-record it (after
// deleting its file) with:
//
//	VCR_MODE=record go test -run TestEmbedderReplay ./pkg/provider/openai/...
func TestEmbedderReplay(t *testing.T) {
	t.Parallel()
	baseURL := vcrtest.StubURL(t, "application/json", `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.6,0.8]}],"model":"text-embedding-3-small","usage":{"prompt_tokens":2,"total_tokens":2}}`)
	e := openai.NewEmbedder([]string{testKey}, openai.DefaultEmbeddingModel, openai.WithBaseURL(baseURL), openai.WithHTTPClient(vcrtest.Client(t, "embeddings")))

	got, err := e.Embed(t.Context(), "hello")
	if err != nil {
		t.Fatalf("Embed() = %v, want nil", err)
	}

	if diff := cmp.Diff([]float64{0.6, 0.8}, got); diff != "" {
		t.Errorf("Embed() mismatch (-want +got):\n%s", diff)
	}
}
