package vcrtest_test

import (
	"net/url"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vmontagh/go-llm-pipeline/pkg/vcrtest"
)

func TestStubURL(t *testing.T) {
	const (
		cassette  = "stub_roundtrip"
		stubReply = `{"reply":"from stub"}`
		reqBody   = `{"prompt":"hi"}`
	)
	t.Chdir(t.TempDir())
	tests := []struct {
		name            string
		mode            string
		wantUnreachable bool
	}{
		{name: "record serves the stub", mode: "record"},
		{name: "replay uses the cassette", wantUnreachable: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(vcrtest.EnvVCRMode, tc.mode)
			base := vcrtest.StubURL(t, "application/json", stubReply)

			got := doPOST(t, vcrtest.Client(t, cassette), base+echoPath, reqBody, nil)

			if diff := cmp.Diff(decodeJSON(t, stubReply), decodeJSON(t, got)); diff != "" {
				t.Errorf("reply mismatch (-want +got):\n%s", diff)
			}
			if gotUnreachable := strings.HasSuffix(hostOf(t, base), ".invalid"); gotUnreachable != tc.wantUnreachable {
				t.Errorf("StubURL() = %q, unreachable = %t, want %t", base, gotUnreachable, tc.wantUnreachable)
			}
		})
	}
}

func hostOf(t *testing.T, raw string) string {
	t.Helper()
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("url.Parse(%q) = %v", raw, err)
	}
	return u.Hostname()
}
