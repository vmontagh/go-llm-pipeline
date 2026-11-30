package analyzer

import (
	"fmt"
	"reflect"
	"strings"
)

// MissingQuotes returns the quotes that do not appear in source, in input
// order. A quote matches when it is an exact substring of source after runs of
// whitespace in both are collapsed to one space and the quote is trimmed. An
// empty quote never matches, because it proves nothing.
func MissingQuotes(source string, quotes []string) []string {
	text := collapseSpace(source)
	var missing []string
	for _, q := range quotes {
		nq := collapseSpace(q)
		if nq == "" || !strings.Contains(text, nq) {
			missing = append(missing, q)
		}
	}
	return missing
}

// collapseSpace trims s and replaces each whitespace run with one space.
func collapseSpace(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

// grounding holds a WithGrounding check; quotes is a func(T) []string.
type grounding struct {
	source string
	quotes any
}

// WithGrounding makes Extract reject a result unless every quote that quotes
// returns appears in source (see MissingQuotes). A rejected result is retried
// with feedback listing the missing quotes, like a schema violation; when the
// attempts run out, the error wraps ErrUngrounded. T must be Extract's type
// parameter, or Extract returns ErrOptionType. A nil quotes is ignored.
func WithGrounding[T any](source string, quotes func(T) []string) ExtractOption {
	return extractOptionFunc(func(c *extractConfig) {
		if quotes != nil {
			c.grounding = &grounding{source: source, quotes: quotes}
		}
	})
}

// groundingCheck returns the per-result check for g, or a no-op when g is nil.
// The check returns the feedback for the next attempt and an error wrapping
// ErrUngrounded when quotes are missing.
func groundingCheck[T any](g *grounding) (func(value T, schema map[string]any, raw string) (FeedbackInput, error), error) {
	if g == nil {
		return func(T, map[string]any, string) (FeedbackInput, error) { return FeedbackInput{}, nil }, nil
	}
	quotes, ok := g.quotes.(func(T) []string)
	if !ok {
		return nil, fmt.Errorf("%w: WithGrounding takes %T, want %v", ErrOptionType, g.quotes, reflect.TypeFor[func(T) []string]())
	}
	return func(value T, schema map[string]any, raw string) (FeedbackInput, error) {
		missing := MissingQuotes(g.source, quotes(value))
		if len(missing) == 0 {
			return FeedbackInput{}, nil
		}
		return FeedbackInput{Schema: schema, Raw: raw, Ungrounded: missing}, fmt.Errorf("%w: %q", ErrUngrounded, missing)
	}, nil
}
