package gemini_test

import (
	stdcmp "cmp"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"testing/synctest"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
	"github.com/vmontagh/go-llm-pipeline/pkg/provider/gemini"
	"github.com/vmontagh/go-llm-pipeline/pkg/vcrtest"
)

// reply is one canned API response; a zero status means 200 OK.
type reply struct {
	status int
	body   string
}

// newEmbedder returns an Embedder whose requests get replies in order, the
// last one repeating, and the request bodies it sends.
func newEmbedder(t *testing.T, replies ...reply) (e *gemini.Embedder, sent *[]string) {
	t.Helper()
	var bodies []string
	client := &http.Client{Transport: roundTripper(func(r *http.Request) (*http.Response, error) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body: %v", err)
		}
		rep := replies[min(len(bodies), len(replies)-1)]
		bodies = append(bodies, string(b))
		return &http.Response{StatusCode: stdcmp.Or(rep.status, http.StatusOK), Body: io.NopCloser(strings.NewReader(rep.body)), Header: http.Header{}}, nil
	})}
	return gemini.NewEmbedder([]string{testAPIKey}, gemini.DefaultEmbeddingModel, gemini.WithHTTPClient(client)), &bodies
}

// embed calls Embed with the only input when one is set, else EmbedBatch.
func embed(t *testing.T, e *gemini.Embedder, inputs []string, one bool) ([][]float64, error) {
	t.Helper()
	if !one {
		return e.EmbedBatch(t.Context(), inputs)
	}
	v, err := e.Embed(t.Context(), inputs[0])
	if v == nil {
		return nil, err
	}
	return [][]float64{v}, err
}

type roundTripper func(*http.Request) (*http.Response, error)

func (f roundTripper) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// apiStatus returns the HTTP status of a *gemini.APIError in err, or 0.
func apiStatus(err error) int {
	if apiErr, ok := errors.AsType[*gemini.APIError](err); ok {
		return apiErr.StatusCode
	}
	return 0
}

func TestEmbedder(t *testing.T) {
	t.Parallel()
	const aRequest = `{"requests":[{"model":"models/gemini-embedding-001","content":{"parts":[{"text":"a"}]}}]}`
	const abRequest = `{"requests":[{"model":"models/gemini-embedding-001","content":{"parts":[{"text":"a"}]}},{"model":"models/gemini-embedding-001","content":{"parts":[{"text":"b"}]}}]}`
	var (
		a         = []string{"a"}
		ab        = []string{"a", "b"}
		ok        = reply{body: `{"embeddings":[{"values":[1,0]},{"values":[0,1]}]}`}
		throttled = reply{status: http.StatusTooManyRequests}
	)
	type result struct {
		Embeddings [][]float64
		Sent       []string
		// APIStatus is the status of a returned *gemini.APIError.
		APIStatus int
		Err       error
	}
	tests := []struct {
		name   string
		inputs []string
		// one calls Embed instead of EmbedBatch.
		one     bool
		replies []reply
		want    result
	}{
		{name: "vectors_in_input_order", inputs: ab, replies: []reply{ok}, want: result{Embeddings: [][]float64{{1, 0}, {0, 1}}, Sent: []string{abRequest}}},
		{name: "empty_input", inputs: []string{"a", ""}, replies: []reply{ok}, want: result{Err: provpkg.ErrEmptyInput}},
		{name: "bad_request_is_not_retried", inputs: ab, replies: []reply{{status: http.StatusBadRequest}}, want: result{Sent: []string{abRequest}, APIStatus: http.StatusBadRequest}},
		{name: "throttling_is_retried", inputs: ab, replies: []reply{throttled, ok}, want: result{Embeddings: [][]float64{{1, 0}, {0, 1}}, Sent: []string{abRequest, abRequest}}},
		{name: "malformed_json", inputs: ab, replies: []reply{{body: `{"embeddings":`}}, want: result{Sent: []string{abRequest}, Err: provpkg.ErrInvalidResponsePart}},
		{name: "missing_embedding", inputs: ab, replies: []reply{{body: `{"embeddings":[{"values":[1,0]}]}`}}, want: result{Sent: []string{abRequest}, Err: provpkg.ErrInvalidResponsePart}},
		{name: "mixed_dimensions", inputs: ab, replies: []reply{{body: `{"embeddings":[{"values":[1,0]},{"values":[1]}]}`}}, want: result{Sent: []string{abRequest}, Err: provpkg.ErrDimensionMismatch}},
		{name: "embed_one_input", inputs: a, one: true, replies: []reply{{body: `{"embeddings":[{"values":[1,0]}]}`}}, want: result{Embeddings: [][]float64{{1, 0}}, Sent: []string{aRequest}}},
		{name: "embed_empty_input", inputs: []string{""}, one: true, replies: []reply{{body: `{"embeddings":[{"values":[1,0]}]}`}}, want: result{Err: provpkg.ErrEmptyInput}},
		{name: "embed_bad_request", inputs: a, one: true, replies: []reply{{status: http.StatusBadRequest}}, want: result{Sent: []string{aRequest}, APIStatus: http.StatusBadRequest}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				e, sent := newEmbedder(t, tc.replies...)

				embs, err := embed(t, e, tc.inputs, tc.one)

				got := result{Embeddings: embs, Sent: *sent, APIStatus: apiStatus(err), Err: err}
				if got.APIStatus != 0 {
					got.Err = nil
				}
				if diff := cmp.Diff(tc.want, got, cmpopts.EquateErrors()); diff != "" {
					t.Errorf("embed(%q, one=%t) mismatch (-want +got):\n%s", tc.inputs, tc.one, diff)
				}
			})
		})
	}
}

// TestEmbedderReplay replays stub-only cassettes. Re-record one (after
// deleting its file) with:
//
//	VCR_MODE=record go test -run TestEmbedderReplay/<name> ./pkg/provider/gemini/...
func TestEmbedderReplay(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		cassette string
		// one calls Embed instead of EmbedBatch.
		one    bool
		inputs []string
		reply  string
		want   [][]float64
	}{
		{name: "one_input", cassette: "embeddings", one: true, inputs: []string{"hello"}, reply: `{"embeddings":[{"values":[0.6,0.8]}]}`, want: [][]float64{{0.6, 0.8}}},
		{
			name: "batch_in_input_order", cassette: "embeddings_batch", inputs: []string{"hello", "world"},
			reply: `{"embeddings":[{"values":[0.6,0.8]},{"values":[0.8,0.6]}]}`, want: [][]float64{{0.6, 0.8}, {0.8, 0.6}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			baseURL := vcrtest.StubURL(t, "application/json", tc.reply)
			e := gemini.NewEmbedder([]string{testAPIKey}, gemini.DefaultEmbeddingModel, gemini.WithBaseURL(baseURL), gemini.WithHTTPClient(vcrtest.Client(t, tc.cassette)))

			got, err := embed(t, e, tc.inputs, tc.one)
			if err != nil {
				t.Fatalf("embed(%q, one=%t) = %v, want nil", tc.inputs, tc.one, err)
			}

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("embed(%q, one=%t) mismatch (-want +got):\n%s", tc.inputs, tc.one, diff)
			}
		})
	}
}
