package analyzer

import (
	"errors"
	"fmt"
	"reflect"
)

// WithCheck makes Extract reject a decoded result when check returns an error,
// such as a quote missing from the source (see CheckQuotes). The error text is
// fed back to the model and the call retried, like a schema violation; when
// the attempts run out, Extract's error wraps check's error. Several checks
// all run, and their errors are joined. T must be Extract's type parameter, or
// Extract returns ErrOptionType before any provider call. A nil check is
// ignored.
func WithCheck[T any](check func(T) error) ExtractOption {
	return extractOptionFunc(func(c *extractConfig) {
		if check != nil {
			c.checks = append(c.checks, check)
		}
	})
}

// resultCheck returns one function running every WithCheck in checks, or
// ErrOptionType when one was built for a type other than T. ExtractOption
// cannot carry T, so the check types are verified here at run time.
func resultCheck[T any](checks []any) (func(T) error, error) {
	typed := make([]func(T) error, 0, len(checks))
	for _, c := range checks {
		f, ok := c.(func(T) error)
		if !ok {
			return nil, fmt.Errorf("%w: WithCheck takes %T, want %v", ErrOptionType, c, reflect.TypeFor[func(T) error]())
		}
		typed = append(typed, f)
	}
	return func(v T) error {
		errs := make([]error, len(typed))
		for i, f := range typed {
			errs[i] = f(v)
		}
		return errors.Join(errs...)
	}, nil
}
