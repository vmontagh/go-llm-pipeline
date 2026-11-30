package gemini_test

import (
	stdcmp "cmp"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
	"github.com/vmontagh/go-llm-pipeline/pkg/provider/gemini"
	"github.com/vmontagh/go-llm-pipeline/pkg/vcrtest"
)

// sentRequest is what the embedder sent.
type sentRequest struct {
	Path string
	Key  string
	Body string
}

// replyingClient returns a client that answers every request with status
// and body, and records the last request in sent.
func replyingClient(t *testing.T, status int, body string, sent *sentRequest) *http.Client {
	t.Helper()
	return &http.Client{Transport: roundTripper(func(r *http.Request) (*http.Response, error) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body: %v", err)
		}
		*sent = sentRequest{Path: r.URL.Path, Key: r.Header.Get("X-Goog-Api-Key"), Body: string(b)}
		return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(body)), Header: http.Header{}}, nil
	})}
}

type roundTripper func(*http.Request) (*http.Response, error)

func (f roundTripper) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestEmbedderEmbedBatch(t *testing.T) {
	t.Parallel()
	const okBody = `{"embeddings":[{"values":[1,0]},{"values":[0,1]}]}`
	wantSent := sentRequest{
		Path: apiVersionPath + "/models/" + gemini.DefaultEmbeddingModel + ":batchEmbedContents",
		Key:  testAPIKey,
		Body: `{"requests":[{"model":"models/gemini-embedding-001","content":{"parts":[{"text":"a"}]}},{"model":"models/gemini-embedding-001","content":{"parts":[{"text":"b"}]}}]}`,
	}
	type result struct {
		Embeddings [][]float64
		Sent       sentRequest
		// APIError holds a *gemini.APIError by value; Err holds other errors.
		APIError gemini.APIError
		Err      error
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
		{name: "bad_request", status: http.StatusBadRequest, body: `{"error":{"message":"bad"}}`, want: result{Sent: wantSent, APIError: gemini.APIError{StatusCode: http.StatusBadRequest, Message: "bad"}}},
		{name: "malformed_json", body: `{"embeddings":`, want: result{Sent: wantSent, Err: provpkg.ErrInvalidResponsePart}},
		{name: "missing_embedding", body: `{"embeddings":[{"values":[1,0]}]}`, want: result{Sent: wantSent, Err: provpkg.ErrInvalidResponsePart}},
		{name: "mixed_dimensions", body: `{"embeddings":[{"values":[1,0]},{"values":[1]}]}`, want: result{Sent: wantSent, Err: provpkg.ErrDimensionMismatch}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var sent sentRequest
			inputs := tc.inputs
			if inputs == nil {
				inputs = []string{"a", "b"}
			}
			e := gemini.NewEmbedder([]string{testAPIKey}, gemini.DefaultEmbeddingModel, gemini.WithHTTPClient(replyingClient(t, stdcmp.Or(tc.status, http.StatusOK), tc.body, &sent)))

			embs, err := e.EmbedBatch(t.Context(), inputs)

			got := result{Embeddings: embs, Sent: sent, Err: err}
			if apiErr, ok := errors.AsType[*gemini.APIError](err); ok {
				got.APIError, got.Err = *apiErr, nil
			}
			if diff := cmp.Diff(tc.want, got, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("EmbedBatch(%q) mismatch (-want +got):\n%s", inputs, diff)
			}
		})
	}
}

// TestEmbedderReplay replays a stub-only cassette. Re-record it (after
// deleting its file) with:
//
//	VCR_MODE=record go test -run TestEmbedderReplay ./pkg/provider/gemini/...
func TestEmbedderReplay(t *testing.T) {
	t.Parallel()
	baseURL := vcrtest.StubURL(t, "application/json", `{"embeddings":[{"values":[0.6,0.8]}]}`)
	e := gemini.NewEmbedder([]string{testAPIKey}, gemini.DefaultEmbeddingModel, gemini.WithBaseURL(baseURL), gemini.WithHTTPClient(vcrtest.Client(t, "embeddings")))

	got, err := e.Embed(t.Context(), "hello")
	if err != nil {
		t.Fatalf("Embed() = %v, want nil", err)
	}

	if diff := cmp.Diff([]float64{0.6, 0.8}, got); diff != "" {
		t.Errorf("Embed() mismatch (-want +got):\n%s", diff)
	}
}
