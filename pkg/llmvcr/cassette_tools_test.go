package llmvcr_test

import (
	"bytes"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/vmontagh/go-llm-pipeline/pkg/llmvcr"
)

const (
	cassetteFormatVersion = 2
	cassetteExt           = ".yaml"
	cannedText            = `{"tags":["cat"]}`
	jsonContentType       = "application/json"
	longURLPathLen        = 120
	retryAfter            = "30"
)

type reply struct {
	Code int
	Body string
}

type patchedResponse struct {
	Code       int
	RetryAfter []string
}

func saveCassette(t *testing.T, dir, name string, interactions ...llmvcr.Interaction) string {
	t.Helper()
	base := filepath.Join(dir, name)
	c := &llmvcr.Cassette{Version: cassetteFormatVersion, Interactions: interactions}
	if err := llmvcr.SaveCassette(base+cassetteExt, c); err != nil {
		t.Fatalf("SaveCassette(%q) = %v", base+cassetteExt, err)
	}
	return base
}

func loadCassette(t *testing.T, path string) *llmvcr.Cassette {
	t.Helper()
	c, err := llmvcr.LoadCassette(path)
	if err != nil {
		t.Fatalf("LoadCassette(%q) = %v", path, err)
	}
	return c
}

func replay(t *testing.T, interactions []llmvcr.Interaction) []reply {
	t.Helper()
	path := saveCassette(t, t.TempDir(), "replay", interactions...)
	rec, err := llmvcr.New(path, llmvcr.ModeReplayOnly)
	if err != nil {
		t.Fatalf("New(%q, ModeReplayOnly) = %v", path, err)
	}
	t.Cleanup(func() { stopRec(t, rec) })
	got := make([]reply, 0, len(interactions))
	for i := range interactions {
		got = append(got, post(t, rec.HTTPClient(), interactions[i].Request.URL))
	}
	return got
}

func post(t *testing.T, client *http.Client, u string) reply {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, u, bytes.NewBufferString("{}"))
	if err != nil {
		t.Fatalf("NewRequestWithContext(%q) = %v", u, err)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST %s = %v", u, err)
	}
	defer closeBody(t, resp)
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("reading body of POST %s = %v", u, err)
	}
	return reply{Code: resp.StatusCode, Body: string(raw)}
}

func repliesOf(interactions []llmvcr.Interaction) []reply {
	want := make([]reply, 0, len(interactions))
	for i := range interactions {
		want = append(want, reply{Code: interactions[i].Response.Code, Body: interactions[i].Response.Body})
	}
	return want
}

func TestCannedInteractions_Replay(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name         string
		interactions []llmvcr.Interaction
	}{
		{name: "gemini", interactions: []llmvcr.Interaction{
			llmvcr.GeminiInteraction(http.StatusTooManyRequests, llmvcr.GeminiQuotaExceeded()),
			llmvcr.GeminiInteraction(http.StatusOK, llmvcr.GeminiResponse(cannedText)),
		}},
		{name: "openai", interactions: []llmvcr.Interaction{
			llmvcr.OpenAIInteraction(http.StatusTooManyRequests, llmvcr.OpenAIQuotaExceeded()),
			llmvcr.OpenAIInteraction(http.StatusOK, llmvcr.OpenAIResponse(cannedText)),
		}},
		{name: "ollama", interactions: []llmvcr.Interaction{
			llmvcr.OllamaInteraction(http.StatusTooManyRequests, llmvcr.OllamaQuotaExceeded()),
			llmvcr.OllamaInteraction(http.StatusOK, llmvcr.OllamaResponse(cannedText)),
		}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			got := replay(t, tc.interactions)

			if diff := cmp.Diff(repliesOf(tc.interactions), got); diff != "" {
				t.Errorf("replayed %s replies mismatch (-want +got):\n%s", tc.name, diff)
			}
		})
	}
}

func TestInspectCassette(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	short := llmvcr.OllamaInteraction(http.StatusOK, llmvcr.OllamaResponse(cannedText))
	long := llmvcr.OpenAIInteraction(http.StatusTooManyRequests, llmvcr.OpenAIQuotaExceeded())
	long.Request.URL += "?" + strings.Repeat("q", longURLPathLen)
	path := saveCassette(t, dir, "inspect", short, long) + cassetteExt

	var out bytes.Buffer
	if err := llmvcr.InspectCassette(&out, path); err != nil {
		t.Fatalf("InspectCassette(%q) = %v", path, err)
	}

	got := out.String()
	for _, want := range []string{"(Interactions: 2)", short.Request.URL, "-> 200", "-> 429", "..."} {
		if !strings.Contains(got, want) {
			t.Errorf("InspectCassette(%q) output missing %q:\n%s", path, want, got)
		}
	}
	if strings.Contains(got, long.Request.URL) {
		t.Errorf("InspectCassette(%q) printed the over-long URL untruncated:\n%s", path, got)
	}
}

func TestCassetteTools_MissingFile(t *testing.T) {
	t.Parallel()
	missing := filepath.Join(t.TempDir(), "absent.yaml")
	tests := []struct {
		name string
		run  func() error
	}{
		{name: "InspectCassette", run: func() error { return llmvcr.InspectCassette(io.Discard, missing) }},
		{name: "FormatCassette", run: func() error { _, err := llmvcr.FormatCassette(missing); return err }},
		{name: "PatchInteractionBody", run: func() error { _, err := llmvcr.PatchInteractionBody(missing, 0, true, "new"); return err }},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if diff := cmp.Diff(os.ErrNotExist, tc.run(), cmpopts.EquateErrors()); diff != "" {
				t.Errorf("%s(%q) error mismatch (-want +got):\n%s", tc.name, missing, diff)
			}
		})
	}
}

func TestFormatCassette(t *testing.T) {
	t.Parallel()
	const compactBody = `{"a":1}`
	pretty := llmvcr.FormatJSON(compactBody)
	tests := []struct {
		name        string
		body        string
		contentType string
		wantChanged bool
		wantBody    string
	}{
		{name: "compact JSON is formatted", body: compactBody, contentType: jsonContentType, wantChanged: true, wantBody: pretty},
		{name: "formatted JSON is untouched", body: pretty, contentType: jsonContentType, wantBody: pretty},
		{name: "non-JSON body is untouched", body: compactBody, contentType: "text/plain", wantBody: compactBody},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			in := llmvcr.OllamaInteraction(http.StatusOK, tc.body)
			in.Response.ContentLength = len(tc.body)
			in.Response.Headers["Content-Type"] = []string{tc.contentType}
			path := saveCassette(t, t.TempDir(), "format", in) + cassetteExt

			gotChanged, err := llmvcr.FormatCassette(path)
			if err != nil {
				t.Fatalf("FormatCassette(%q) = %v", path, err)
			}

			if gotChanged != tc.wantChanged {
				t.Errorf("FormatCassette(%q) changed = %t, want %t", path, gotChanged, tc.wantChanged)
			}
			if diff := cmp.Diff(tc.wantBody, loadCassette(t, path).Interactions[0].Response.Body); diff != "" {
				t.Errorf("FormatCassette(%q) saved body mismatch (-want +got):\n%s", path, diff)
			}
		})
	}
}

func TestPatchInteractionBody(t *testing.T) {
	t.Parallel()
	const (
		oldRequest  = `{"prompt":"hello"}`
		oldResponse = `{"reply":"world"}`
		newBody     = `{"patched":true}`
	)
	tests := []struct {
		name      string
		index     int
		isRequest bool
		want      llmvcr.Interaction
		wantErr   error
	}{
		{name: "patches the request", isRequest: true, want: bodies(newBody, oldResponse)},
		{name: "patches the response", want: bodies(oldRequest, newBody)},
		{name: "index past the end", index: 1, want: bodies(oldRequest, oldResponse), wantErr: llmvcr.ErrIndexOutOfBounds},
		{name: "negative index", index: -1, want: bodies(oldRequest, oldResponse), wantErr: llmvcr.ErrIndexOutOfBounds},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			path := saveCassette(t, t.TempDir(), "patch", bodies(oldRequest, oldResponse)) + cassetteExt

			_, err := llmvcr.PatchInteractionBody(path, tc.index, tc.isRequest, newBody)

			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("PatchInteractionBody(%d) error mismatch (-want +got):\n%s", tc.index, diff)
			}
			if diff := cmp.Diff(tc.want, loadCassette(t, path).Interactions[0], cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("PatchInteractionBody(%d) saved interaction mismatch (-want +got):\n%s", tc.index, diff)
			}
		})
	}
}

func bodies(request, response string) llmvcr.Interaction {
	return llmvcr.Interaction{
		Request: llmvcr.InteractionReq{
			Body:          request,
			ContentLength: len(request),
			Headers:       map[string][]string{"Content-Length": {strconv.Itoa(len(request))}},
		},
		Response: llmvcr.InteractionResp{
			Body:          response,
			ContentLength: len(response),
			Headers:       map[string][]string{"Content-Length": {strconv.Itoa(len(response))}},
		},
	}
}

func TestExecuteAll(t *testing.T) {
	t.Parallel()
	match := llmvcr.URLContains(":generateContent")
	tests := []struct {
		name      string
		scenarios []llmvcr.Scenario
		want      *patchedResponse
		wantErr   error
	}{
		{
			name: "chained scenarios apply every patch",
			scenarios: []llmvcr.Scenario{
				{BaseCassette: "base", TargetCassette: "mid", Patches: []llmvcr.Patch{
					{Match: match, Action: llmvcr.ReplaceStatusCode(http.StatusTooManyRequests)},
				}},
				{BaseCassette: "mid", TargetCassette: "target", Patches: []llmvcr.Patch{
					{Match: match, Action: llmvcr.ReplaceHeaders(map[string][]string{"Retry-After": {retryAfter}})},
				}},
			},
			want: &patchedResponse{Code: http.StatusTooManyRequests, RetryAfter: []string{retryAfter}},
		},
		{
			name: "invalid patch stops the run",
			scenarios: []llmvcr.Scenario{
				{BaseCassette: "base", TargetCassette: "mid", Patches: []llmvcr.Patch{{}}},
				{BaseCassette: "base", TargetCassette: "target"},
			},
			wantErr: llmvcr.ErrInvalidPatch,
		},
		{
			name:      "missing base cassette",
			scenarios: []llmvcr.Scenario{{BaseCassette: "absent", TargetCassette: "target"}},
			wantErr:   os.ErrNotExist,
		},
		{name: "no scenarios"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			saveCassette(t, dir, "base", llmvcr.GeminiInteraction(http.StatusOK, llmvcr.GeminiResponse(cannedText)))

			err := llmvcr.ExecuteAll(inDir(dir, tc.scenarios))

			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("ExecuteAll() error mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.want, targetResponse(t, filepath.Join(dir, "target"+cassetteExt))); diff != "" {
				t.Errorf("ExecuteAll() target status and Retry-After mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func inDir(dir string, scenarios []llmvcr.Scenario) []llmvcr.Scenario {
	out := make([]llmvcr.Scenario, 0, len(scenarios))
	for _, s := range scenarios {
		s.BaseCassette = filepath.Join(dir, s.BaseCassette+cassetteExt)
		s.TargetCassette = filepath.Join(dir, s.TargetCassette+cassetteExt)
		out = append(out, s)
	}
	return out
}

func targetResponse(t *testing.T, path string) *patchedResponse {
	t.Helper()
	c, err := llmvcr.LoadCassette(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		t.Fatalf("LoadCassette(%q) = %v", path, err)
	}
	resp := c.Interactions[0].Response
	return &patchedResponse{Code: resp.Code, RetryAfter: resp.Headers["Retry-After"]}
}

func TestReplaceHeaders(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		before  map[string][]string
		replace map[string][]string
		want    map[string][]string
	}{
		{
			name:    "nil headers",
			replace: map[string][]string{"X-Test": {"1"}},
			want:    map[string][]string{"X-Test": {"1"}},
		},
		{
			name:    "overrides a header and keeps the rest",
			before:  map[string][]string{"A": {"1"}, "B": {"2"}},
			replace: map[string][]string{"B": {"3"}},
			want:    map[string][]string{"A": {"1"}, "B": {"3"}},
		},
		{
			name:   "empty replacement keeps headers",
			before: map[string][]string{"A": {"1"}},
			want:   map[string][]string{"A": {"1"}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			in := llmvcr.Interaction{Response: llmvcr.InteractionResp{Headers: tc.before}}

			got, err := llmvcr.ReplaceHeaders(tc.replace).Apply(&in, nil)
			if err != nil {
				t.Fatalf("ReplaceHeaders(%v).Apply() = %v", tc.replace, err)
			}

			if diff := cmp.Diff([]map[string][]string{tc.want}, headersOf(got)); diff != "" {
				t.Errorf("ReplaceHeaders(%v).Apply() headers mismatch (-want +got):\n%s", tc.replace, diff)
			}
		})
	}
}

func headersOf(interactions []llmvcr.Interaction) []map[string][]string {
	got := make([]map[string][]string, 0, len(interactions))
	for i := range interactions {
		got = append(got, interactions[i].Response.Headers)
	}
	return got
}
