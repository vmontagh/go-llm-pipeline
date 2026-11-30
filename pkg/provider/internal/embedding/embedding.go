// Package embedding holds the input checks and the key-rotating retry loop
// shared by the provider embedders.
package embedding

import (
	"context"
	"errors"
	"fmt"
	"time"

	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
)

// Default retry budget for an embedding request.
const (
	DefaultMaxRetries  = 2
	DefaultBaseBackoff = 200 * time.Millisecond
	DefaultMaxBackoff  = 5 * time.Second
	// DefaultQuotaCooldown parks a key whose quota is used up. It matches the
	// TierLongTransientBounded cooldown in policy.DefaultRetryPolicy.
	DefaultQuotaCooldown = time.Hour
)

// Validate returns every problem with model and inputs, joined.
func Validate(model string, inputs []string) error {
	var errs []error
	if len(inputs) == 0 {
		errs = append(errs, provpkg.ErrEmptyInput)
	}
	for i, in := range inputs {
		if in == "" {
			errs = append(errs, fmt.Errorf("%w: input at index %d", provpkg.ErrEmptyInput, i))
		}
	}
	if model == "" {
		errs = append(errs, provpkg.ErrEmptyModel)
	}
	return errors.Join(errs...)
}

// Check returns embeddings when it holds wantN vectors of one non-zero
// dimension.
func Check(embeddings [][]float64, wantN int) ([][]float64, error) {
	if len(embeddings) != wantN {
		return nil, fmt.Errorf("%w: got %d embeddings, want %d", provpkg.ErrInvalidResponsePart, len(embeddings), wantN)
	}
	dim := len(embeddings[0])
	for i, v := range embeddings {
		if len(v) != dim {
			return nil, fmt.Errorf("%w: embedding %d has dimension %d, want %d", provpkg.ErrDimensionMismatch, i, len(v), dim)
		}
	}
	if dim == 0 {
		return nil, fmt.Errorf("%w: empty embedding vector", provpkg.ErrInvalidResponsePart)
	}
	return embeddings, nil
}

// Classifier maps a failed attempt to a retry tier and the error to report.
// Every provider transport implements it.
type Classifier interface {
	ClassifyError(provpkg.ClassifyInput, provpkg.RetryContext) provpkg.ErrorTier
	EnrichError(tier provpkg.ErrorTier, rawErr error, body []byte) error
}

// Attempt sends one request using the leased key. On failure it returns a
// result with Outcome OutcomeProviderError (retried by tier) or
// OutcomeTerminal.
type Attempt func(ctx context.Context, lease *provpkg.Lease[string]) ([][]float64, provpkg.CallResult)

// Retrier runs an Attempt until it succeeds, fails terminally, or uses up
// MaxRetries retries. A rate-limited key is put in cooldown, so the next
// attempt uses another key when the pool has one.
type Retrier struct {
	Keys        *provpkg.KeyPool[string]
	Classifier  Classifier
	MaxRetries  int
	BaseBackoff time.Duration
	// MaxBackoff caps the growing backoff; zero means no cap. A longer
	// Retry-After on a server error still wins.
	MaxBackoff time.Duration
	// QuotaCooldown parks a key whose quota is used up.
	QuotaCooldown time.Duration
	// Sleep waits for d or until ctx is done.
	Sleep func(ctx context.Context, d time.Duration) error
}

// outcome is the result of one attempt.
type outcome struct {
	embeddings [][]float64
	err        error
	retry      bool
	// wait is the least time to wait before the next attempt.
	wait time.Duration
}

// Do runs attempt and checks that it returns wantN embeddings.
func (r *Retrier) Do(ctx context.Context, wantN int, attempt Attempt) ([][]float64, error) {
	var lastErr error
	backoff := r.BaseBackoff
	for i := 0; i <= r.MaxRetries; i++ {
		if i > 0 {
			if err := r.Sleep(ctx, backoff); err != nil {
				return nil, fmt.Errorf("waiting to retry: %w", errors.Join(err, lastErr))
			}
			backoff *= 2
			if r.MaxBackoff > 0 {
				backoff = min(backoff, r.MaxBackoff)
			}
		}
		lease, err := r.acquire(ctx, lastErr)
		if err != nil {
			return nil, err
		}
		o := r.try(ctx, lease, i, backoff, attempt)
		if !o.retry {
			if o.err != nil {
				return nil, o.err
			}
			return Check(o.embeddings, wantN)
		}
		lastErr = o.err
		backoff = max(backoff, o.wait)
	}
	return nil, fmt.Errorf("retry budget exhausted after %d attempts: %w", r.MaxRetries+1, lastErr)
}

// acquire leases a key. Waiting for a cooling key does not use up a retry,
// because no request is sent.
func (r *Retrier) acquire(ctx context.Context, lastErr error) (*provpkg.Lease[string], error) {
	for {
		lease, err := r.Keys.Acquire(ctx)
		if !errors.Is(err, provpkg.ErrAllKeysCoolingDown) {
			if err != nil {
				return nil, fmt.Errorf("acquiring key: %w", errors.Join(err, lastErr))
			}
			return lease, nil
		}
		if err := r.Sleep(ctx, r.Keys.MinCooldown()); err != nil {
			return nil, fmt.Errorf("waiting for a key: %w", errors.Join(err, lastErr))
		}
	}
}

// try sends one request with lease and settles the lease. backoff is the
// key cooldown after a rate limit without a longer Retry-After.
func (r *Retrier) try(ctx context.Context, lease *provpkg.Lease[string], attemptIdx int, backoff time.Duration, attempt Attempt) outcome {
	embeddings, res := attempt(ctx, lease)
	if res.Outcome == provpkg.OutcomeSuccess {
		lease.Release()
		return outcome{embeddings: embeddings}
	}
	if res.Outcome != provpkg.OutcomeProviderError || ctx.Err() != nil {
		lease.Release()
		return outcome{err: res.Err}
	}
	tier := r.Classifier.ClassifyError(provpkg.ClassifyInput{
		Err:        res.Err,
		StatusCode: res.StatusCode,
		Body:       res.Body,
		RetryAfter: res.RetryAfter,
	}, provpkg.RetryContext{Attempt: attemptIdx})
	err := r.Classifier.EnrichError(tier, res.Err, res.Body)
	switch tier {
	case provpkg.TierTerminal:
		lease.Release()
		return outcome{err: err}
	case provpkg.TierShortTransient:
		// A server error is not the key's fault, so the key stays available
		// and the server's Retry-After delays the next attempt.
		lease.Release()
		return outcome{err: err, retry: true, wait: res.RetryAfter}
	case provpkg.TierLongTransientBounded, provpkg.TierLongTransientInfinite:
		// A used-up quota will not recover within this call, so only another
		// key can help.
		lease.MarkCooldown(provpkg.TierPolicy{Cooldown: r.QuotaCooldown, HonorRetryAfter: true}, res.RetryAfter)
		return outcome{err: err, retry: r.Keys.Available() > 0}
	default:
		// Retry-After cools only this key; another key can be used at once.
		lease.MarkCooldown(provpkg.TierPolicy{Cooldown: backoff, HonorRetryAfter: true}, res.RetryAfter)
		return outcome{err: err, retry: true}
	}
}

// SleepContext waits for d or until ctx is done, whichever comes first.
func SleepContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return fmt.Errorf("sleeping: %w", ctx.Err())
	case <-timer.C:
		return nil
	}
}
