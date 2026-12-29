package metrics

import "time"

// Editable telemetry thresholds, histogram buckets, and cardinality bounds.
const (
	// DefaultMaxSessions bounds the in-memory session table exposed by GET /api/metrics.
	DefaultMaxSessions = 64

	// DefaultRereadTokens is the uncached prefill token count above which a turn
	// is counted as a cache reread (matching docs/server-log-metrics.md and #555/#624).
	DefaultRereadTokens = 8192

	// LiveIdleAfter guards against stale live progress gauges if a runner stalls silently.
	LiveIdleAfter = 10 * time.Minute
)

var (
	PrefillSecondsBuckets       = []float64{1, 5, 15, 30, 60, 120, 300, 600}
	PrefillTokensBuckets        = []float64{100, 1000, 4096, 8192, 16384, 32768}
	ModelLoadSecondsBuckets     = []float64{10, 30, 60, 120, 180, 240, 300}
	HostCacheSaveSecondsBuckets = []float64{0.25, 0.5, 1, 2, 5, 10, 20, 60}
)
