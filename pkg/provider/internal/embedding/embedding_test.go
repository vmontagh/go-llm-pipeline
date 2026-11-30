package embedding_test

import (
	"context"
	"fmt"
	"net/http"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	provpkg "github.com/vmontagh/go-llm-pipeline/pkg/provider"
	"github.com/vmontagh/go-llm-pipeline/pkg/provider/internal/embedding"
)

func TestValidate(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		model  string
		inputs []string
		want   error
	}{
		{name: "valid", model: "m", inputs: []string{"a", "b"}},
		{name: "no_inputs", model: "m", want: provpkg.ErrEmptyInput},
		{name: "empty_input", model: "m", inputs: []string{"a", ""}, want: provpkg.ErrEmptyInput},
		{name: "empty_model", inputs: []string{"a"}, want: provpkg.ErrEmptyModel},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := embedding.Validate(tc.model, tc.inputs)
			if diff := cmp.Diff(tc.want, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("Validate(%q, %q) mismatch (-want +got):\n%s", tc.model, tc.inputs, diff)
			}
		})
	}
}

func TestCheck(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name       string
		embeddings [][]float64
		wantN      int
		wantErr    error
	}{
		{name: "valid", embeddings: [][]float64{{1, 0}, {0, 1}}, wantN: 2},
		{name: "wrong_count", embeddings: [][]float64{{1, 0}}, wantN: 2, wantErr: provpkg.ErrInvalidResponsePart},
		{name: "mixed_dimensions", embeddings: [][]float64{{1, 0}, {1}}, wantN: 2, wantErr: provpkg.ErrDimensionMismatch},
		{name: "empty_vectors", embeddings: [][]float64{{}}, wantN: 1, wantErr: provpkg.ErrInvalidResponsePart},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := embedding.Check(tc.embeddings, tc.wantN)
			if diff := cmp.Diff(tc.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("Check() error mismatch (-want +got):\n%s", diff)
			}
			if tc.wantErr == nil {
				if diff := cmp.Diff(tc.embeddings, got); diff != "" {
					t.Errorf("Check() mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}
}

// statusClassifier treats 500 as a server error, 429 as a rate limit and
// 402 as a used-up quota.
type statusClassifier struct{}

func (statusClassifier) ClassifyError(in provpkg.ClassifyInput, _ provpkg.RetryContext) provpkg.ErrorTier {
	switch in.StatusCode {
	case http.StatusInternalServerError:
		return provpkg.TierShortTransient
	case http.StatusTooManyRequests:
		return provpkg.TierShortRateLimit
	case http.StatusPaymentRequired:
		return provpkg.TierLongTransientBounded
	default:
		return provpkg.TierTerminal
	}
}

func (statusClassifier) EnrichError(tier provpkg.ErrorTier, rawErr error, _ []byte) error {
	switch tier {
	case provpkg.TierShortRateLimit:
		return fmt.Errorf("%w: %w", provpkg.ErrRateLimitExceeded, rawErr)
	case provpkg.TierLongTransientBounded:
		return fmt.Errorf("%w: %w", provpkg.ErrQuotaExceeded, rawErr)
	default:
		return rawErr
	}
}

const (
	baseBackoff = time.Second
	maxBackoff  = 3 * time.Second
	retryAfter  = 7 * time.Second
	quotaWait   = time.Hour
)

var (
	vectors = [][]float64{{1, 0}}

	succeeded   = attemptResult{embeddings: vectors, res: provpkg.CallResult{Outcome: provpkg.OutcomeSuccess}}
	serverError = attemptResult{res: provpkg.CallResult{Outcome: provpkg.OutcomeProviderError, StatusCode: http.StatusInternalServerError, Err: provpkg.ErrUnexpectedStatus}}
	rateLimited = attemptResult{res: provpkg.CallResult{Outcome: provpkg.OutcomeProviderError, StatusCode: http.StatusTooManyRequests, Err: provpkg.ErrUnexpectedStatus}}
	quotaUsed   = attemptResult{res: provpkg.CallResult{Outcome: provpkg.OutcomeProviderError, StatusCode: http.StatusPaymentRequired, Err: provpkg.ErrUnexpectedStatus}}
	serverBusy  = attemptResult{res: provpkg.CallResult{Outcome: provpkg.OutcomeProviderError, StatusCode: http.StatusInternalServerError, RetryAfter: retryAfter, Err: provpkg.ErrUnexpectedStatus}}
	retryLater  = attemptResult{res: provpkg.CallResult{Outcome: provpkg.OutcomeProviderError, StatusCode: http.StatusTooManyRequests, RetryAfter: retryAfter}}
	badRequest  = attemptResult{res: provpkg.CallResult{Outcome: provpkg.OutcomeProviderError, StatusCode: http.StatusBadRequest, Err: provpkg.ErrUnexpectedStatus}}
	// unreadable is terminal even though its status alone would be retried.
	unreadable = attemptResult{res: provpkg.CallResult{Outcome: provpkg.OutcomeTerminal, StatusCode: http.StatusInternalServerError, Err: provpkg.ErrInvalidResponsePart}}
	// canceled fails because the caller canceled the request.
	canceled = attemptResult{res: serverError.res, cancels: true}
)

type attemptResult struct {
	embeddings [][]float64
	res        provpkg.CallResult
	// cancels cancels the context during the attempt.
	cancels bool
}

// newRetrier returns a Retrier over keys whose first key is cooling for
// cooled. Call it inside a synctest bubble, so the pool and the waits use
// fake time.
func newRetrier(t *testing.T, keys []string, maxRetries int, cooled time.Duration) *embedding.Retrier {
	t.Helper()
	pool := provpkg.NewKeyPool(keys)
	if cooled > 0 {
		lease, err := pool.Acquire(t.Context())
		if err != nil {
			t.Fatalf("Acquire() = %v, want nil", err)
		}
		lease.MarkCooldown(provpkg.TierPolicy{Cooldown: cooled}, 0)
	}
	return &embedding.Retrier{
		Keys:          pool,
		Classifier:    statusClassifier{},
		MaxRetries:    maxRetries,
		BaseBackoff:   baseBackoff,
		MaxBackoff:    maxBackoff,
		QuotaCooldown: quotaWait,
	}
}

func TestRetrierDo(t *testing.T) {
	t.Parallel()
	type result struct {
		Embeddings [][]float64
		Keys       []string
		Elapsed    time.Duration
		// Available is the number of keys not cooling when Do returns.
		Available int
		Err       error
	}
	tests := []struct {
		name       string
		keys       []string
		maxRetries int
		cooled     time.Duration
		// timeout, when set, is the context deadline.
		timeout  time.Duration
		attempts []attemptResult
		want     result
	}{
		{name: "first_try", keys: []string{"k1"}, attempts: []attemptResult{succeeded}, want: result{Embeddings: vectors, Keys: []string{"k1"}, Available: 1}},
		{
			name: "server_error_retries", keys: []string{"k1"}, maxRetries: 1,
			attempts: []attemptResult{serverError, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k1"}, Elapsed: baseBackoff, Available: 1},
		},
		{
			name: "server_retry_after_outlasts_backoff", keys: []string{"k1"}, maxRetries: 1,
			attempts: []attemptResult{serverBusy, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k1"}, Elapsed: retryAfter, Available: 1},
		},
		{
			name: "rate_limit_switches_key", keys: []string{"k1", "k2"}, maxRetries: 1,
			attempts: []attemptResult{rateLimited, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k2"}, Elapsed: baseBackoff, Available: 2},
		},
		{
			name: "retry_after_cools_the_only_key", keys: []string{"k1"}, maxRetries: 1,
			attempts: []attemptResult{retryLater, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k1"}, Elapsed: retryAfter, Available: 1},
		},
		{
			name: "retry_after_does_not_delay_another_key", keys: []string{"k1", "k2"}, maxRetries: 1,
			attempts: []attemptResult{retryLater, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k2"}, Elapsed: baseBackoff, Available: 1},
		},
		{
			name: "waits_for_a_cooling_key", keys: []string{"k1"}, maxRetries: 1, cooled: retryAfter,
			attempts: []attemptResult{succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1"}, Elapsed: retryAfter, Available: 1},
		},
		{
			name: "waiting_for_a_key_does_not_use_a_retry", keys: []string{"k1"}, maxRetries: 2, cooled: retryAfter,
			attempts: []attemptResult{serverError, serverError, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k1", "k1"}, Elapsed: retryAfter + baseBackoff + 2*baseBackoff, Available: 1},
		},
		{
			name: "used_up_quota_switches_key", keys: []string{"k1", "k2"}, maxRetries: 1,
			attempts: []attemptResult{quotaUsed, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k2"}, Elapsed: baseBackoff, Available: 1},
		},
		{
			name: "used_up_quota_on_the_last_key_is_returned", keys: []string{"k1"}, maxRetries: 2,
			attempts: []attemptResult{quotaUsed},
			want:     result{Keys: []string{"k1"}, Err: provpkg.ErrQuotaExceeded},
		},
		{
			name: "backoff_doubles_up_to_the_cap", keys: []string{"k1"}, maxRetries: 3,
			attempts: []attemptResult{serverError, serverError, serverError, succeeded},
			want:     result{Embeddings: vectors, Keys: []string{"k1", "k1", "k1", "k1"}, Elapsed: baseBackoff + 2*baseBackoff + maxBackoff, Available: 1},
		},
		{
			name: "server_errors_leave_the_key_available", keys: []string{"k1"}, maxRetries: 1,
			attempts: []attemptResult{serverError, serverError},
			want:     result{Keys: []string{"k1", "k1"}, Elapsed: baseBackoff, Available: 1, Err: provpkg.ErrUnexpectedStatus},
		},
		{
			name: "rate_limits_leave_the_key_cooling", keys: []string{"k1"}, maxRetries: 1,
			attempts: []attemptResult{rateLimited, rateLimited},
			want:     result{Keys: []string{"k1", "k1"}, Elapsed: baseBackoff, Err: provpkg.ErrRateLimitExceeded},
		},
		{
			name: "deadline_during_retry_wait", keys: []string{"k1"}, maxRetries: 1, timeout: baseBackoff / 2,
			attempts: []attemptResult{serverError},
			want:     result{Keys: []string{"k1"}, Elapsed: baseBackoff / 2, Available: 1, Err: context.DeadlineExceeded},
		},
		{
			name: "deadline_while_waiting_for_a_key", keys: []string{"k1"}, maxRetries: 1, cooled: retryAfter, timeout: baseBackoff,
			want: result{Elapsed: baseBackoff, Err: context.DeadlineExceeded},
		},
		{name: "canceled_request_is_not_retried", keys: []string{"k1"}, maxRetries: 1, attempts: []attemptResult{canceled}, want: result{Keys: []string{"k1"}, Available: 1, Err: provpkg.ErrUnexpectedStatus}},
		{name: "terminal_status", keys: []string{"k1"}, maxRetries: 1, attempts: []attemptResult{badRequest}, want: result{Keys: []string{"k1"}, Available: 1, Err: provpkg.ErrUnexpectedStatus}},
		{name: "terminal_outcome_is_not_retried", keys: []string{"k1"}, maxRetries: 1, attempts: []attemptResult{unreadable}, want: result{Keys: []string{"k1"}, Available: 1, Err: provpkg.ErrInvalidResponsePart}},
		{name: "no_keys", want: result{Err: provpkg.ErrMissingAPIKey}},
		{
			name: "wrong_count", keys: []string{"k1"},
			attempts: []attemptResult{{embeddings: [][]float64{{1}, {1}}, res: succeeded.res}},
			want:     result{Keys: []string{"k1"}, Available: 1, Err: provpkg.ErrInvalidResponsePart},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				r := newRetrier(t, tc.keys, tc.maxRetries, tc.cooled)
				ctx, cancel := withTimeout(t, tc.timeout)
				start := time.Now()
				var keys []string

				embs, err := r.Do(ctx, len(vectors), func(_ context.Context, lease *provpkg.Lease[string]) ([][]float64, provpkg.CallResult) {
					if len(keys) == len(tc.attempts) {
						t.Fatalf("Do() sent more than %d requests", len(tc.attempts))
					}
					a := tc.attempts[len(keys)]
					keys = append(keys, lease.Value)
					if a.cancels {
						cancel()
					}
					return a.embeddings, a.res
				})

				got := result{Embeddings: embs, Keys: keys, Elapsed: time.Since(start), Available: r.Keys.Available(), Err: err}
				if diff := cmp.Diff(tc.want, got, cmpopts.EquateErrors()); diff != "" {
					t.Errorf("Do() mismatch (-want +got):\n%s", diff)
				}
			})
		})
	}
}

// withTimeout returns the test context, with a deadline after timeout when
// it is set.
func withTimeout(t *testing.T, timeout time.Duration) (context.Context, context.CancelFunc) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	if timeout > 0 {
		ctx, cancel = context.WithTimeout(t.Context(), timeout)
	}
	t.Cleanup(cancel)
	return ctx, cancel
}

func TestSleepContext(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		d        time.Duration
		canceled bool
		// timeout, when set, is the context deadline.
		timeout time.Duration
		want    error
	}{
		{name: "elapses", d: time.Hour},
		{name: "zero_returns_the_context_error", canceled: true, want: context.Canceled},
		{name: "deadline_while_waiting", d: time.Hour, timeout: time.Minute, want: context.DeadlineExceeded},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := withTimeout(t, tc.timeout)
				if tc.canceled {
					cancel()
				}

				err := embedding.SleepContext(ctx, tc.d)

				if diff := cmp.Diff(tc.want, err, cmpopts.EquateErrors()); diff != "" {
					t.Errorf("SleepContext(%v) mismatch (-want +got):\n%s", tc.d, diff)
				}
			})
		})
	}
}
