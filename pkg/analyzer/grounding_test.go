package analyzer_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vmontagh/go-llm-pipeline/pkg/analyzer"
)

func TestMissingQuotes(t *testing.T) {
	t.Parallel()

	const source = "Photos must be posted within\n\t30 days.  No watermarks, please."
	tests := []struct {
		name   string
		quotes []string
		want   []string
	}{
		{name: "no_quotes"},
		{name: "exact_substring", quotes: []string{"No watermarks"}},
		{name: "whitespace_differs", quotes: []string{"posted within 30 days.\nNo"}},
		{name: "surrounding_whitespace_is_trimmed", quotes: []string{"  within 30 days "}},
		{name: "missing_quote", quotes: []string{"within 60 days"}, want: []string{"within 60 days"}},
		{name: "case_differs", quotes: []string{"no watermarks"}, want: []string{"no watermarks"}},
		{name: "empty_quote", quotes: []string{""}, want: []string{""}},
		{name: "whitespace_only_quote", quotes: []string{" \n"}, want: []string{" \n"}},
		{name: "missing_quotes_keep_input_order", quotes: []string{"zeta", "Photos", "alpha"}, want: []string{"zeta", "alpha"}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := analyzer.MissingQuotes(source, tc.quotes)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("MissingQuotes(%q) mismatch (-want +got):\n%s", tc.quotes, diff)
			}
		})
	}
}
