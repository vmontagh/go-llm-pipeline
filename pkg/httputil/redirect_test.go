package httputil

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
)

var errTest = errors.New("test error")

// Paths the test servers route.
const (
	rootPath = "/"
	nextPath = "/next"
	okPath   = "/ok"
)

// routes maps request paths to handlers for serve.
type routes map[string]http.Handler

// serve starts a test server for r and closes it when the test ends. Closing
// also closes every idle connection in http.DefaultTransport, the pool shared
// by all clients without their own Transport, even those to other servers.
func serve(t *testing.T, r routes) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	for path, h := range r {
		mux.Handle(path, h)
	}
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

// redirectTo answers with a 307 to target.
func redirectTo(target string) http.Handler {
	return http.RedirectHandler(target, http.StatusTemporaryRedirect)
}

// counter counts the requests a handler receives.
type counter struct{ hits atomic.Int32 }

// count wraps next, which may be nil for a handler that answers 200 OK.
func (c *counter) count(next http.Handler) http.Handler {
	return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		c.hits.Add(1)
		if next != nil {
			next.ServeHTTP(rw, r)
		}
	})
}

// newSink starts a server that must never be reached; check it with
// assertRefused.
func newSink(t *testing.T) (*httptest.Server, *counter) {
	t.Helper()
	var c counter
	return serve(t, routes{rootPath: c.count(nil)}), &c
}

// assertRefused checks that err is a cross-origin refusal and that sink got
// no request.
func assertRefused(t *testing.T, err error, sink *counter) {
	t.Helper()
	if !errors.Is(err, ErrCrossOriginRedirect) {
		t.Errorf("Do() error = %v, want %v", err, ErrCrossOriginRedirect)
	}
	if got := sink.hits.Load(); got != 0 {
		t.Errorf("redirect target received %d requests, want 0", got)
	}
}

// newRedirectServer answers every request with a 307 to target(srv), where
// srv is the redirecting server itself.
func newRedirectServer(t *testing.T, newServer func(http.Handler) *httptest.Server, target func(srv *httptest.Server) string) *httptest.Server {
	t.Helper()
	var srv *httptest.Server
	srv = newServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		http.Redirect(rw, r, target(srv), http.StatusTemporaryRedirect)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// post sends a POST through c and returns the response body.
func post(t *testing.T, c *http.Client, target string) (string, error) {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, target, http.NoBody)
	if err != nil {
		t.Fatalf("NewRequest(%q) error = %v", target, err)
	}
	resp, err := c.Do(req)
	if err != nil {
		return "", err
	}
	defer func() {
		if err := resp.Body.Close(); err != nil {
			t.Errorf("closing response body: %v", err)
		}
	}()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("reading response: %v", err)
	}
	return string(b), nil
}

func TestSameOriginClientRefusesCrossOrigin(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name      string
		newServer func(http.Handler) *httptest.Server
		target    func(redirector, sink *httptest.Server) string
	}{
		{
			name:      "different host",
			newServer: httptest.NewServer,
			target:    func(_, sink *httptest.Server) string { return sink.URL },
		},
		{
			name:      "HTTPS to HTTP downgrade on the same host",
			newServer: httptest.NewTLSServer,
			target: func(redirector, _ *httptest.Server) string {
				return "http://" + redirector.Listener.Addr().String()
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			sink, hits := newSink(t)
			redirector := newRedirectServer(t, tt.newServer, func(srv *httptest.Server) string { return tt.target(srv, sink) })

			_, err := post(t, SameOriginClient(redirector.Client(), 0), redirector.URL)

			assertRefused(t, err, hits)
		})
	}
}

// Not parallel: its clients reuse http.DefaultTransport's idle connections
// between redirect hops, and another test's serve cleanup would close them.
func TestSameOriginClientRechecksAfterCallerCheckRedirect(t *testing.T) {
	tests := []struct {
		name string
		// rewrite runs inside the caller's CheckRedirect; host is the sink's.
		rewrite func(req *http.Request, via []*http.Request, host string)
	}{
		{
			name:    "callback rewrites the redirect URL",
			rewrite: func(req *http.Request, _ []*http.Request, host string) { req.URL.Host = host },
		},
		{
			name: "callback also rewrites the first request URL",
			rewrite: func(req *http.Request, via []*http.Request, host string) {
				req.URL.Host = host
				via[0].URL.Host = host
			},
		},
		{
			name: "callback rewrites only the first request URL before a cross-origin hop",
			rewrite: func(_ *http.Request, via []*http.Request, host string) {
				if len(via) == 1 {
					via[0].URL.Host = host
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sink, hits := newSink(t)
			srv := serve(t, routes{rootPath: redirectTo(nextPath), nextPath: redirectTo(sink.URL)})
			caller := &http.Client{CheckRedirect: func(req *http.Request, via []*http.Request) error {
				tt.rewrite(req, via, sink.Listener.Addr().String())
				return nil
			}}

			_, err := post(t, SameOriginClient(caller, 0), srv.URL)

			assertRefused(t, err, hits)
		})
	}
}

// Not parallel: its clients reuse http.DefaultTransport's idle connections
// between redirect hops, and another test's serve cleanup would close them.
func TestSameOriginClientFollowsSameOrigin(t *testing.T) {
	const okBody = "ok"
	accept := func(*http.Request, []*http.Request) error { return nil }
	reject := func(*http.Request, []*http.Request) error { return errTest }
	tests := []struct {
		name    string
		client  *http.Client
		want    string
		wantErr error
	}{
		{name: "nil client", want: okBody},
		{name: "client without CheckRedirect", client: &http.Client{}, want: okBody},
		{name: "caller CheckRedirect accepts", client: &http.Client{CheckRedirect: accept}, want: okBody},
		{name: "caller CheckRedirect rejects", client: &http.Client{CheckRedirect: reject}, wantErr: errTest},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ok := http.HandlerFunc(func(rw http.ResponseWriter, _ *http.Request) {
				if _, err := io.WriteString(rw, okBody); err != nil {
					t.Errorf("WriteString() = %v", err)
				}
			})
			srv := serve(t, routes{rootPath: redirectTo(okPath), okPath: ok})

			got, err := post(t, SameOriginClient(tt.client, 0), srv.URL)

			if diff := cmp.Diff(tt.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("Do() error mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("Do() body mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Not parallel: its clients reuse http.DefaultTransport's idle connections
// between redirect hops, and another test's serve cleanup would close them.
func TestSameOriginClientStopsRedirectLoop(t *testing.T) {
	tests := []struct {
		name   string
		client *http.Client
	}{
		{name: "default client"},
		{
			name:   "caller callback accepts every redirect",
			client: &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return nil }},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var loop counter
			srv := serve(t, routes{rootPath: loop.count(redirectTo(rootPath))})

			_, err := post(t, SameOriginClient(tt.client, 0), srv.URL)

			if !errors.Is(err, ErrTooManyRedirects) {
				t.Errorf("Do() error = %v, want %v", err, ErrTooManyRedirects)
			}
			// net/http's documented default limit, stated independently of
			// maxRedirects.
			const wantHits = 10
			if got := loop.hits.Load(); got != wantHits {
				t.Errorf("server hits = %d, want %d", got, wantHits)
			}
		})
	}
}

func TestSameOriginClientTimeout(t *testing.T) {
	t.Parallel()
	const (
		callerTimeout = time.Minute
		timeout       = time.Second
	)
	tests := []struct {
		name    string
		timeout time.Duration
		want    time.Duration
	}{
		{name: "positive timeout replaces the caller's", timeout: timeout, want: timeout},
		{name: "zero keeps the caller's", want: callerTimeout},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			caller := &http.Client{Timeout: callerTimeout}

			got := SameOriginClient(caller, tt.timeout)

			if diff := cmp.Diff(tt.want, got.Timeout); diff != "" {
				t.Errorf("Timeout mismatch (-want +got):\n%s", diff)
			}
			if caller.Timeout != callerTimeout || caller.CheckRedirect != nil {
				t.Errorf("caller client was mutated: Timeout = %v, CheckRedirect set = %t", caller.Timeout, caller.CheckRedirect != nil)
			}
		})
	}
}

func TestSameOriginRedirectsOrigin(t *testing.T) {
	t.Parallel()
	tests := []struct {
		// from is the first request URL; empty means no earlier request.
		from, to string
		wantErr  error
	}{
		{from: "https://example.com/a", to: "https://EXAMPLE.com/b"},
		{from: "https://example.com/a", to: "https://example.com:443/b"},
		{from: "http://example.com:80/a", to: "HTTP://example.com/b"},
		{from: "http://[::1]:8080/a", to: "http://[::1]:8080/b"},
		{from: "http://[FE80::1%25eth0]:8080/a", to: "http://[fe80::1%25eth0]:8080/b"},
		{from: "https://kelvin.example/a", to: "https://\u212Aelvin.example/b"},
		{from: "https://example.com/a", to: "https://example.com:8443/b", wantErr: ErrCrossOriginRedirect},
		{from: "https://example.com/a", to: "http://example.com:443/b", wantErr: ErrCrossOriginRedirect},
		{from: "https://example.com/a", to: "https://api.example.com/b", wantErr: ErrCrossOriginRedirect},
		{from: "https://i.example/a", to: "https://\u0130.example/b", wantErr: ErrCrossOriginRedirect},
		{from: "http://[fe80::1%25ethA]:8080/a", to: "http://[fe80::1%25etha]:8080/b", wantErr: ErrCrossOriginRedirect},
		// IDNA rejects '_', so these names fall back to an exact match.
		{from: "https://a_b.example/a", to: "https://A_B.example/b", wantErr: ErrCrossOriginRedirect},
		{to: "https://example.com/b", wantErr: ErrCrossOriginRedirect},
	}
	for _, tt := range tests {
		t.Run(tt.from+" to "+tt.to, func(t *testing.T) {
			t.Parallel()
			var via []*http.Request
			if tt.from != "" {
				via = append(via, httptest.NewRequestWithContext(t.Context(), http.MethodGet, tt.from, http.NoBody))
			}
			to := httptest.NewRequestWithContext(t.Context(), http.MethodGet, tt.to, http.NoBody)

			err := sameOriginRedirects(nil)(to, via)

			if diff := cmp.Diff(tt.wantErr, err, cmpopts.EquateErrors()); diff != "" {
				t.Errorf("redirect %q to %q error mismatch (-want +got):\n%s", tt.from, tt.to, diff)
			}
		})
	}
}
