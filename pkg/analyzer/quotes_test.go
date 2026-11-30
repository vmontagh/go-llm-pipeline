package analyzer_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/vmontagh/go-llm-pipeline/pkg/analyzer"
)

func TestCheckQuotes(t *testing.T) {
	t.Parallel()

	const (
		source = "Photos must be posted within\n\t30 days.  No watermarks &amp; borders, \u201cplease\u201d. \u5199\u771f\u306f30\u65e5\u4ee5\u5185\u306b\u64ae\u5f71 \u03ba\u03b1\u03bb\u03bf\u03c2 \u03bb\u03bf\u03b3\u03bf\u03c2"
		// upperGreek is the source's "καλος λογος" in capitals; lowering it
		// gives a non-final σ where the source has the final ς.
		upperGreek = "\u039a\u0391\u039b\u039f\u03a3 \u039b\u039f\u0393\u039f\u03a3"
		// sixKanji is six characters but eighteen bytes long.
		sixKanji     = "\u65e5\u4ee5\u5185\u306b\u64ae\u5f71"
		shortMinLen  = 2
		strictMinLen = 20
	)
	tests := []struct {
		name    string
		quotes  []string
		opts    []analyzer.QuoteOption
		wantErr error
	}{
		{name: "no_quotes"},
		{name: "exact_substring", quotes: []string{"No watermarks"}},
		{name: "whitespace_differs", quotes: []string{"posted within 30 days.\nNo"}},
		{name: "surrounding_whitespace_is_trimmed", quotes: []string{"  within 30 days "}},
		{name: "case_differs", quotes: []string{"NO WATERMARKS"}},
		{name: "case_differs_with_final_sigma", quotes: []string{upperGreek}},
		{name: "html_entity_decoded", quotes: []string{"watermarks & borders"}},
		{name: "curly_quotes_straightened", quotes: []string{`borders, "please"`}},
		{name: "every_quote_found", quotes: []string{"No watermarks", "Photos must"}},
		{name: "missing_quote", quotes: []string{"within 60 days"}, wantErr: analyzer.ErrUngrounded},
		{name: "one_of_several_missing", quotes: []string{"No watermarks", "within 60 days"}, wantErr: analyzer.ErrUngrounded},
		{name: "empty_quote", quotes: []string{""}, wantErr: analyzer.ErrUngrounded},
		{name: "whitespace_only_quote", quotes: []string{" \n"}, wantErr: analyzer.ErrUngrounded},
		{name: "too_short", quotes: []string{"Photos"}, wantErr: analyzer.ErrUngrounded},
		{name: "length_counts_characters_not_bytes", quotes: []string{sixKanji}, wantErr: analyzer.ErrUngrounded},
		{name: "lower_min_len", quotes: []string{"No"}, opts: []analyzer.QuoteOption{analyzer.WithMinQuoteLen(shortMinLen)}},
		{name: "higher_min_len", quotes: []string{"No watermarks"}, opts: []analyzer.QuoteOption{analyzer.WithMinQuoteLen(strictMinLen)}, wantErr: analyzer.ErrUngrounded},
		{name: "min_len_below_one_is_ignored", quotes: []string{"No"}, opts: []analyzer.QuoteOption{analyzer.WithMinQuoteLen(0)}, wantErr: analyzer.ErrUngrounded},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := analyzer.CheckQuotes(source, tc.quotes, tc.opts...)
			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("CheckQuotes(%q) error mismatch (-want +got):\n%s", tc.quotes, diff)
			}
		})
	}
}
