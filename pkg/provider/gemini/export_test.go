package gemini

import (
	"context"
	"time"
)

// SetEmbedderSleep replaces e's wait between retries, so tests can drive it
// with a fake clock.
func SetEmbedderSleep(e *Embedder, sleep func(context.Context, time.Duration) error) {
	e.retrier.Sleep = sleep
}
