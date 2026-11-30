package analyzer

import (
	"errors"
	"fmt"
	"html"
	"strings"
	"unicode"
	"unicode/utf8"
)

// defaultMinQuoteLen is the shortest quote, in characters, that CheckQuotes
// accepts: shorter text such as "No" appears almost anywhere and proves
// nothing. It counts characters rather than words so it suits languages
// written without spaces.
const defaultMinQuoteLen = 8

// typographicFolds maps typographic punctuation to the ASCII forms models
// tend to emit, so a model that straightens a curly quote still matches.
var typographicFolds = strings.NewReplacer(
	"\u2018", "'", "\u2019", "'", "\u201a", "'", "\u201b", "'",
	"\u201c", `"`, "\u201d", `"`, "\u201e", `"`, "\u201f", `"`,
	"\u2013", "-", "\u2014", "-", "\u2026", "...",
)

// quoteConfig holds CheckQuotes settings.
type quoteConfig struct {
	minLen int
}

// QuoteOption configures CheckQuotes.
type QuoteOption func(*quoteConfig)

// WithMinQuoteLen sets the shortest quote, in characters after normalization,
// that CheckQuotes accepts. The default is 8. Values below 1 are ignored.
func WithMinQuoteLen(n int) QuoteOption {
	return func(c *quoteConfig) {
		if n >= 1 {
			c.minLen = n
		}
	}
}

// CheckQuotes returns nil when every quote appears in source, and otherwise an
// error wrapping ErrUngrounded for each quote that is missing or too short
// (see WithMinQuoteLen). Matching ignores letter case, whitespace runs, HTML
// entities and typographic quote marks, dashes and ellipses. Use it inside a
// WithCheck to make Extract retry until the model quotes source exactly.
func CheckQuotes(source string, quotes []string, opts ...QuoteOption) error {
	cfg := quoteConfig{minLen: defaultMinQuoteLen}
	for _, o := range opts {
		o(&cfg)
	}
	text := normalizeQuote(source)
	var errs []error
	for _, q := range quotes {
		nq := normalizeQuote(q)
		switch {
		case utf8.RuneCountInString(nq) < cfg.minLen:
			errs = append(errs, fmt.Errorf("%w: %q is too short to prove anything, quote at least %d characters", ErrUngrounded, q, cfg.minLen))
		case !strings.Contains(text, nq):
			errs = append(errs, fmt.Errorf("%w: %q is not in the source, copy it exactly", ErrUngrounded, q))
		}
	}
	return errors.Join(errs...)
}

// normalizeQuote decodes HTML entities, folds typographic punctuation and
// letter case, trims s and collapses each whitespace run to one space.
func normalizeQuote(s string) string {
	s = strings.Map(foldCase, typographicFolds.Replace(html.UnescapeString(s)))
	return strings.Join(strings.Fields(s), " ")
}

// foldCase maps r to the smallest rune in its Unicode case-folding orbit, so
// every case variant compares equal. strings.ToLower misses some, such as the
// Greek final sigma: it lowers "Σ" to "σ", never to "ς".
func foldCase(r rune) rune {
	smallest := r
	for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
		smallest = min(smallest, f)
	}
	return smallest
}
