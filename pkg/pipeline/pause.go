package pipeline

import (
	"context"
	"errors"
	"sync"
)

// ErrDraining is returned by [PauseGate.WaitIfPaused] once [PauseGate.Stop] has
// been called on the gate. It signals a graceful shutdown: callers should stop
// enqueuing new work and let in-flight and already-queued items drain to
// completion. It is deliberately distinct from context.Canceled so that
// draining does not abort the request context — errors.Is(err, context.Canceled)
// is false for a drain — leaving in-flight LLM/HTTP calls to finish normally.
var ErrDraining = errors.New("pipeline draining")

// PauseGate is a concurrency-safe pause/resume gate with a terminal drain state.
//
// It has three externally observable modes that map onto the pipeline lifecycle
// described in the package doc:
//
//   - Running (default): [PauseGate.WaitIfPaused] returns nil immediately.
//   - Paused: [PauseGate.WaitIfPaused] blocks until [PauseGate.Resume] is
//     called or ctx is cancelled.
//   - Draining: after [PauseGate.Stop], [PauseGate.WaitIfPaused] returns
//     [ErrDraining] for all current and future waiters, and Pause/Resume become
//     no-ops.
//
// Stop is terminal and takes precedence over pause/resume, so a graceful
// shutdown can be requested at any time without racing an in-progress pause.
// The zero value is a usable Running gate.
type PauseGate struct {
	mu       sync.Mutex
	paused   bool
	stopping bool
	resumeCh chan struct{}
	drainCh  chan struct{}
	waiters  int
	parked   []parkedWatch

	// waitHook, if non-nil, is invoked just before WaitIfPaused blocks on a
	// paused gate. It lets tests synchronize on a caller actually reaching the
	// blocked path; it is never set in production code.
	waitHook func()
}

// parkedWatch is a pending WaitersParked channel, closed once n callers park.
type parkedWatch struct {
	n  int
	ch chan struct{}
}

// NewPauseGate creates a new PauseGate in the unpaused state.
func NewPauseGate() *PauseGate {
	return &PauseGate{}
}

// Pause pauses the gate. If already paused or stopping, Pause is a no-op.
func (g *PauseGate) Pause() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stopping {
		return
	}
	if !g.paused {
		g.paused = true
		g.resumeCh = make(chan struct{})
	}
}

// Resume unpauses the gate and unblocks all waiting callers.
// If not paused or stopping, Resume is a no-op.
func (g *PauseGate) Resume() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stopping {
		return
	}
	if g.paused {
		g.paused = false
		close(g.resumeCh)
		g.resumeCh = nil
	}
}

// Stop transitions the gate into a terminal draining state and unblocks all
// current and future waiters with ErrDraining. Stop is idempotent and takes
// precedence over pause/resume: once stopped, Pause and Resume are no-ops and
// WaitIfPaused returns ErrDraining immediately.
func (g *PauseGate) Stop() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stopping {
		return
	}
	g.stopping = true
	close(g.drainChLocked())
	if g.paused {
		g.paused = false
		close(g.resumeCh)
		g.resumeCh = nil
	}
}

// drainChLocked lazily initializes and returns the drain broadcast channel. It
// must be called with g.mu held so the zero-value gate works without
// NewPauseGate.
func (g *PauseGate) drainChLocked() chan struct{} {
	if g.drainCh == nil {
		g.drainCh = make(chan struct{})
	}
	return g.drainCh
}

// Draining returns a channel that is closed when Stop is called. It lets
// callers select on a graceful drain instead of polling IsStopping.
func (g *PauseGate) Draining() <-chan struct{} {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.drainChLocked()
}

// IsPaused reports whether the gate is currently paused.
func (g *PauseGate) IsPaused() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.paused
}

// IsStopping reports whether the gate has been asked to stop (drain).
func (g *PauseGate) IsStopping() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.stopping
}

// Waiters reports the number of callers parked in WaitIfPaused. A caller is
// counted from just before it blocks until it returns, so a caller that has
// just been released may remain counted briefly until it unwinds. To wait for
// callers to park, use WaitersParked.
func (g *PauseGate) Waiters() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.waiters
}

// WaitersParked returns a channel that is closed once at least n callers are
// parked in WaitIfPaused, so callers can select on it instead of polling
// Waiters. The channel is already closed if n callers are parked or n <= 0.
func (g *PauseGate) WaitersParked(n int) <-chan struct{} {
	g.mu.Lock()
	defer g.mu.Unlock()
	ch := make(chan struct{})
	if g.waiters >= n {
		close(ch)
		return ch
	}
	g.parked = append(g.parked, parkedWatch{n: n, ch: ch})
	return ch
}

// notifyParkedLocked closes every pending WaitersParked channel whose count
// is reached. It must be called with g.mu held.
func (g *PauseGate) notifyParkedLocked() {
	pending := g.parked[:0]
	for _, w := range g.parked {
		if g.waiters >= w.n {
			close(w.ch)
			continue
		}
		pending = append(pending, w)
	}
	clear(g.parked[len(pending):])
	g.parked = pending
}

// WaitIfPaused returns ErrDraining if the gate is stopping. Otherwise, if the
// gate is paused, it blocks until Resume is called, Stop is called (returning
// ErrDraining), or ctx is cancelled (returning ctx.Err()). If neither paused
// nor stopping, it returns nil immediately.
func (g *PauseGate) WaitIfPaused(ctx context.Context) error {
	g.mu.Lock()
	if g.stopping {
		g.mu.Unlock()
		return ErrDraining
	}
	if !g.paused {
		g.mu.Unlock()
		return nil
	}
	ch := g.resumeCh
	hook := g.waitHook
	g.waiters++
	g.notifyParkedLocked()
	g.mu.Unlock()

	defer func() {
		g.mu.Lock()
		g.waiters--
		g.mu.Unlock()
	}()

	if hook != nil {
		hook()
	}

	select {
	case <-ch:
		g.mu.Lock()
		stopping := g.stopping
		g.mu.Unlock()
		if stopping {
			return ErrDraining
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
