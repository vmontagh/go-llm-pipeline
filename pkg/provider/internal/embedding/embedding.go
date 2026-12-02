// Package embedding holds the input checks and the key-rotating retry loop
// shared by the provider embedders.
package embedding

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/cenkalti/backoff/v4"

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

const (
	backoffMultiplier = 2
	noBackoffCap      = time.Duration(math.MaxInt64)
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

// Retrier runs an Attempt with github.com/cenkalti/backoff until it
// succeeds, fails terminally, or uses up MaxRetries retries. It adds what the
// library cannot know: each attempt leases a key, a rate-limited key cools
// down so the next attempt uses another key, and a server's Retry-After
// stretches the wait.
type Retrier struct {
	Keys       *provpkg.KeyPool[string]
	Classifier Classifier
	MaxRetries int
	// BaseBackoff is the first wait between attempts; each later wait
	// doubles. MaxBackoff caps it; zero means no cap. A longer Retry-After on
	// a server error still wins.
	BaseBackoff time.Duration
	MaxBackoff  time.Duration
	// QuotaCooldown parks a key whose quota is used up.
	QuotaCooldown time.Duration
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
	waits := r.waits()
	attempts := 0
	embs, err := backoff.RetryWithData(func() ([][]float64, error) {
		lease, err := acquire(ctx, r.Keys)
		if err != nil {
			return nil, backoff.Permanent(err)
		}
		o := r.try(ctx, lease, attempts, waits.next, attempt)
		attempts++
		if o.retry {
			waits.retryAfter = o.wait
			return nil, o.err
		}
		if o.err != nil {
			return nil, backoff.Permanent(o.err)
		}
		return o.embeddings, nil
	}, backoff.WithContext(backoff.WithMaxRetries(waits, uint64(max(r.MaxRetries, 0))), ctx))
	if err != nil {
		return nil, fmt.Errorf("after %d attempts: %w", attempts, err)
	}
	embs, err = Check(embs, wantN)
	if err != nil {
		return nil, fmt.Errorf("checking response: %w", err)
	}
	return embs, nil
}

// waits returns the library's exponential backoff, without jitter so tests
// can predict it.
func (r *Retrier) waits() *stretchedBackOff {
	return &stretchedBackOff{exp: backoff.NewExponentialBackOff(
		backoff.WithInitialInterval(r.BaseBackoff),
		backoff.WithMultiplier(backoffMultiplier),
		backoff.WithRandomizationFactor(0),
		backoff.WithMaxInterval(backoffCap(r.MaxBackoff)),
		backoff.WithMaxElapsedTime(0),
	)}
}

// stretchedBackOff is an exponential backoff whose next wait a server's
// Retry-After can stretch. next is known before the attempt, so a
// rate-limited key cools down for exactly the coming wait.
type stretchedBackOff struct {
	exp        *backoff.ExponentialBackOff
	next       time.Duration
	retryAfter time.Duration
}

// Reset implements backoff.BackOff.
func (b *stretchedBackOff) Reset() {
	b.exp.Reset()
	b.next, b.retryAfter = b.exp.NextBackOff(), 0
}

// NextBackOff implements backoff.BackOff.
func (b *stretchedBackOff) NextBackOff() time.Duration {
	wait := max(b.next, b.retryAfter)
	b.next, b.retryAfter = b.exp.NextBackOff(), 0
	return wait
}

// acquire leases a key. Waiting for a cooling key does not use up a retry,
// because no request is sent.
func acquire(ctx context.Context, keys *provpkg.KeyPool[string]) (*provpkg.Lease[string], error) {
	for {
		lease, err := keys.Acquire(ctx)
		if !errors.Is(err, provpkg.ErrAllKeysCoolingDown) {
			if err != nil {
				return nil, fmt.Errorf("acquiring key: %w", err)
			}
			return lease, nil
		}
		if err := SleepContext(ctx, keys.MinCooldown()); err != nil {
			return nil, fmt.Errorf("waiting for a key: %w", err)
		}
	}
}

// try sends one request with lease and settles the lease. cooldown is the
// key cooldown after a rate limit without a longer Retry-After.
func (r *Retrier) try(ctx context.Context, lease *provpkg.Lease[string], attemptIdx int, cooldown time.Duration, attempt Attempt) outcome {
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
	case provpkg.TierLongTransientBounded:
		// A used-up quota will not recover within this call, so only another
		// key can help.
		lease.MarkCooldown(provpkg.TierPolicy{Cooldown: r.QuotaCooldown, HonorRetryAfter: true}, res.RetryAfter)
		return outcome{err: err, retry: r.Keys.Available() > 0}
	default:
		// Retry-After cools only this key; another key can be used at once.
		lease.MarkCooldown(provpkg.TierPolicy{Cooldown: cooldown, HonorRetryAfter: true}, res.RetryAfter)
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

// backoffCap treats a non-positive cap as no cap.
func backoffCap(maxBackoff time.Duration) time.Duration {
	if maxBackoff <= 0 {
		return noBackoffCap
	}
	return maxBackoff
}
