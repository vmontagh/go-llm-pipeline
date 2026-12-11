package pipeline

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
)

func TestPauseGate(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		run  func(t *testing.T)
	}{
		{
			name: "WaitIfPaused on unpaused gate returns nil immediately",
			run: func(t *testing.T) {
				g := NewPauseGate()
				err := g.WaitIfPaused(t.Context())
				if diff := cmp.Diff(nil, err, cmpopts.EquateErrors()); diff != "" {
					t.Fatalf("WaitIfPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "WaitIfPaused blocks when paused and unblocks on Resume",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Pause()
				if diff := cmp.Diff(true, g.IsPaused()); diff != "" {
					t.Fatalf("IsPaused() diff (-want +got):\n%s", diff)
				}

				startedWaiting := make(chan struct{})
				resumed := make(chan struct{})
				g.waitHook = func() { close(startedWaiting) }

				go func() {
					err := g.WaitIfPaused(t.Context())
					if diff := cmp.Diff(nil, err, cmpopts.EquateErrors()); diff != "" {
						t.Errorf("WaitIfPaused() diff (-want +got):\n%s", diff)
					}
					close(resumed)
				}()

				<-startedWaiting // waiter has reached the blocked path

				select {
				case <-resumed:
					t.Fatal("WaitIfPaused() unblocked before Resume()")
				default:
				}

				g.Resume()
				if diff := cmp.Diff(false, g.IsPaused()); diff != "" {
					t.Fatalf("IsPaused() diff (-want +got):\n%s", diff)
				}

				<-resumed
			},
		},
		{
			name: "WaitIfPaused unblocks with context cancellation",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Pause()

				ctx, cancel := context.WithCancel(t.Context())
				startedWaiting := make(chan struct{})
				errCh := make(chan error, 1)
				g.waitHook = func() { close(startedWaiting) }

				go func() {
					errCh <- g.WaitIfPaused(ctx)
				}()

				<-startedWaiting // waiter has reached the blocked path

				select {
				case <-errCh:
					t.Fatal("WaitIfPaused() unblocked before cancel")
				default:
				}

				cancel()

				err := <-errCh
				if diff := cmp.Diff(context.Canceled, err, cmpopts.EquateErrors()); diff != "" {
					t.Fatalf("WaitIfPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "idempotent pause calls",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Pause()
				g.Pause()
				if diff := cmp.Diff(true, g.IsPaused()); diff != "" {
					t.Errorf("IsPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "idempotent resume calls",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Resume()
				g.Resume()
				if diff := cmp.Diff(false, g.IsPaused()); diff != "" {
					t.Errorf("IsPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "pause then double resume",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Pause()
				g.Resume()
				g.Resume()
				if diff := cmp.Diff(false, g.IsPaused()); diff != "" {
					t.Errorf("IsPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "concurrent pause resume and wait iterations",
			run: func(t *testing.T) {
				g := NewPauseGate()
				var wg sync.WaitGroup

				ctx, cancel := context.WithCancel(t.Context())
				const totalCycles = 100
				var completedCycles atomic.Int64

				for i := 0; i < 8; i++ {
					wg.Add(1)
					go func() {
						defer wg.Done()
						for ctx.Err() == nil {
							err := g.WaitIfPaused(ctx)
							if err != nil && cmp.Diff(context.Canceled, err, cmpopts.EquateErrors()) != "" {
								t.Errorf("WaitIfPaused() unexpected error = %v", err)
							}
							runtime.Gosched()
						}
					}()
				}

				wg.Add(1)
				go func() {
					defer wg.Done()
					for i := 0; i < totalCycles; i++ {
						g.Pause()
						runtime.Gosched()
						g.Resume()
						runtime.Gosched()
						completedCycles.Add(1)
					}
					cancel()
				}()

				wg.Wait()

				if diff := cmp.Diff(int64(totalCycles), completedCycles.Load()); diff != "" {
					t.Errorf("completedCycles diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "WaitIfPaused returns ErrDraining once stopped",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Stop()

				if diff := cmp.Diff(true, g.IsStopping()); diff != "" {
					t.Fatalf("IsStopping() diff (-want +got):\n%s", diff)
				}

				err := g.WaitIfPaused(t.Context())
				if diff := cmp.Diff(ErrDraining, err, cmpopts.EquateErrors()); diff != "" {
					t.Fatalf("WaitIfPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "stop is not context cancellation",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Stop()

				err := g.WaitIfPaused(t.Context())
				if errors.Is(err, context.Canceled) {
					t.Errorf("WaitIfPaused() = %v, want not errors.Is(context.Canceled)", err)
				}
				if !errors.Is(err, ErrDraining) {
					t.Errorf("WaitIfPaused() = %v, want errors.Is(ErrDraining)", err)
				}
			},
		},
		{
			name: "Stop is idempotent and takes precedence over pause and resume",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Stop()
				g.Stop() // idempotent

				g.Pause()  // no-op once stopping
				g.Resume() // no-op once stopping

				if diff := cmp.Diff(true, g.IsStopping()); diff != "" {
					t.Errorf("IsStopping() diff (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(false, g.IsPaused()); diff != "" {
					t.Errorf("IsPaused() diff (-want +got):\n%s", diff)
				}

				err := g.WaitIfPaused(t.Context())
				if diff := cmp.Diff(ErrDraining, err, cmpopts.EquateErrors()); diff != "" {
					t.Errorf("WaitIfPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "Stop unblocks paused waiters with ErrDraining",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Pause()

				startedWaiting := make(chan struct{})
				g.waitHook = func() { close(startedWaiting) }

				errCh := make(chan error, 1)
				go func() {
					errCh <- g.WaitIfPaused(t.Context())
				}()

				<-startedWaiting // waiter is parked on the paused gate

				select {
				case <-errCh:
					t.Fatal("WaitIfPaused() unblocked before Stop()")
				default:
				}

				g.Stop()

				err := <-errCh
				if diff := cmp.Diff(ErrDraining, err, cmpopts.EquateErrors()); diff != "" {
					t.Fatalf("WaitIfPaused() diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "Waiters reflects parked callers",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Pause()

				const waiters = 3
				parked := make(chan struct{}, waiters)
				g.waitHook = func() { parked <- struct{}{} }

				var wg sync.WaitGroup
				for i := 0; i < waiters; i++ {
					wg.Add(1)
					go func() {
						defer wg.Done()
						err := g.WaitIfPaused(t.Context())
						if diff := cmp.Diff(ErrDraining, err, cmpopts.EquateErrors()); diff != "" {
							t.Errorf("WaitIfPaused() diff (-want +got):\n%s", diff)
						}
					}()
				}

				for i := 0; i < waiters; i++ {
					<-parked // all callers have parked and incremented the waiter count
				}

				if diff := cmp.Diff(waiters, g.Waiters()); diff != "" {
					t.Fatalf("Waiters() while parked diff (-want +got):\n%s", diff)
				}

				g.Stop()
				wg.Wait()

				if diff := cmp.Diff(0, g.Waiters()); diff != "" {
					t.Fatalf("Waiters() after unblock diff (-want +got):\n%s", diff)
				}
			},
		},
		{
			name: "Draining channel is closed after Stop",
			run: func(t *testing.T) {
				g := NewPauseGate()
				drain := g.Draining()

				select {
				case <-drain:
					t.Fatal("Draining() closed before Stop()")
				default:
				}

				g.Stop()

				select {
				case <-drain:
				default:
					t.Fatal("Draining() not closed after Stop()")
				}
			},
		},
		{
			name: "Draining called after Stop is already closed",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Stop()

				select {
				case <-g.Draining():
				default:
					t.Fatal("Draining() after Stop() should be already closed")
				}
			},
		},
		{
			name: "zero-value gate Draining works and closes on Stop",
			run: func(t *testing.T) {
				var g PauseGate
				drain := g.Draining()

				select {
				case <-drain:
					t.Fatal("Draining() closed before Stop() on zero-value gate")
				default:
				}

				g.Stop()

				select {
				case <-drain:
				default:
					t.Fatal("Draining() not closed after Stop() on zero-value gate")
				}
			},
		},
		{
			name: "repeated Stop does not double close Draining",
			run: func(t *testing.T) {
				g := NewPauseGate()
				g.Stop()
				g.Stop() // must not panic on a double close

				select {
				case <-g.Draining():
				default:
					t.Fatal("Draining() not closed after Stop()")
				}
			},
		},
		{
			name: "caller selecting on Draining unblocks on Stop",
			run: func(t *testing.T) {
				g := NewPauseGate()
				unblocked := make(chan struct{})

				go func() {
					<-g.Draining()
					close(unblocked)
				}()

				select {
				case <-unblocked:
					t.Fatal("Draining() waiter unblocked before Stop()")
				default:
				}

				g.Stop()
				<-unblocked
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tc.run(t)
		})
	}
}

func TestPauseGateWaitersParked(t *testing.T) {
	t.Parallel()

	// result records, per threshold, whether its channel was closed right after
	// registration and after each later parking step, plus the pending count.
	type result struct {
		Closed  [][]bool
		Pending int
	}
	tests := []struct {
		name          string
		alreadyParked int
		thresholds    []int
		steps         []int
		want          result
	}{
		{name: "already_parked", alreadyParked: 1, thresholds: []int{1}, want: result{Closed: [][]bool{{true}}}},
		{name: "closes_when_first_waiter_parks", thresholds: []int{1}, steps: []int{1}, want: result{Closed: [][]bool{{false}, {true}}, Pending: 1}},
		{name: "waits_for_second_waiter", alreadyParked: 1, thresholds: []int{2}, steps: []int{1}, want: result{Closed: [][]bool{{false}, {true}}, Pending: 1}},
		{name: "stays_open_below_n", alreadyParked: 1, thresholds: []int{3}, steps: []int{1}, want: result{Closed: [][]bool{{false}, {false}}, Pending: 1}},
		{name: "non_positive_n_closed_immediately", thresholds: []int{0}, want: result{Closed: [][]bool{{true}}}},
		{
			name:       "broadcasts_to_each_threshold",
			thresholds: []int{2, 1, 2},
			steps:      []int{1, 1},
			want:       result{Closed: [][]bool{{false, false, false}, {false, true, false}, {true, true, true}}, Pending: 2},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				g := NewPauseGate()
				g.Pause()
				defer g.Stop()
				parkWaiters(t, g, tc.alreadyParked)

				chans := make([]<-chan struct{}, len(tc.thresholds))
				for i, n := range tc.thresholds {
					chans[i] = g.WaitersParked(n)
				}
				got := result{Closed: [][]bool{closedStates(chans)}, Pending: len(g.parked)}
				for _, step := range tc.steps {
					parkWaiters(t, g, step)
					got.Closed = append(got.Closed, closedStates(chans))
				}

				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Errorf("WaitersParked(%v) diff (-want +got):\n%s", tc.thresholds, diff)
				}
			})
		})
	}
}

// parkWaiters starts n callers on the paused gate and waits until they block.
func parkWaiters(t *testing.T, g *PauseGate, n int) {
	t.Helper()
	for range n {
		go func() {
			if err := g.WaitIfPaused(t.Context()); !errors.Is(err, ErrDraining) {
				t.Errorf("WaitIfPaused() = %v, want ErrDraining", err)
			}
		}()
	}
	synctest.Wait()
}

// closedStates reports, for each channel, whether it is closed.
func closedStates(chans []<-chan struct{}) []bool {
	got := make([]bool, len(chans))
	for i, ch := range chans {
		select {
		case <-ch:
			got[i] = true
		default:
		}
	}
	return got
}
