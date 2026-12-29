package metrics

import (
	"sort"
	"sync"
	"time"
)

// CompletionEvent carries one finished request's canonical token and timing counts.
type CompletionEvent struct {
	Model           string
	SessionID       string
	Reason          string
	PromptTokens    int
	CachedTokens    int
	PrefillTokens   int
	PrefillDuration time.Duration
	DecodeTokens    int
	DecodeDuration  time.Duration
	LoadDuration    time.Duration
	CompletedAt     time.Time
}

// Histogram holds cumulative bucket counts for a fixed ascending upper-bound slice.
type Histogram struct {
	Buckets []float64
	Counts  []uint64
	Sum     float64
	Count   uint64
}

func newHistogram(buckets []float64) *Histogram {
	b := make([]float64, len(buckets))
	copy(b, buckets)
	return &Histogram{
		Buckets: b,
		Counts:  make([]uint64, len(buckets)),
	}
}

func (h *Histogram) Observe(v float64) {
	if v < 0 {
		v = 0
	}
	for i, upper := range h.Buckets {
		if v <= upper {
			h.Counts[i]++
		}
	}
	h.Sum += v
	h.Count++
}

func (h *Histogram) clone() Histogram {
	b := make([]float64, len(h.Buckets))
	copy(b, h.Buckets)
	c := make([]uint64, len(h.Counts))
	copy(c, h.Counts)
	return Histogram{
		Buckets: b,
		Counts:  c,
		Sum:     h.Sum,
		Count:   h.Count,
	}
}

// ModelTotals is a point-in-time copy of one model's monotonic counters and histograms.
type ModelTotals struct {
	Model                   string            `json:"model"`
	Requests                uint64            `json:"requests"`
	RequestsByReason        map[string]uint64 `json:"requests_by_reason,omitempty"`
	PromptTokens            uint64            `json:"prompt_tokens"`
	CachedTokens            uint64            `json:"cached_tokens"`
	PrefillTokens           uint64            `json:"prefill_tokens"`
	PrefillSeconds          float64           `json:"prefill_seconds"`
	DecodeTokens            uint64            `json:"decode_tokens"`
	DecodeSeconds           float64           `json:"decode_seconds"`
	Rereads                 uint64            `json:"rereads"`
	RereadSeconds           float64           `json:"reread_seconds"`
	ModelLoads              uint64            `json:"model_loads"`
	ClientAborts            uint64            `json:"client_aborts"`
	HostCacheSaves          uint64            `json:"host_cache_saves,omitempty"`
	HostCacheSavedBytes     uint64            `json:"host_cache_saved_bytes,omitempty"`
	HostCacheLoads          uint64            `json:"host_cache_loads,omitempty"`
	HostCacheRestoredTokens uint64            `json:"host_cache_restored_tokens,omitempty"`
	HostCacheUsedBytes      uint64            `json:"host_cache_used_bytes,omitempty"`
	MTPDraftsProposed       uint64            `json:"mtp_drafts_proposed,omitempty"`
	MTPDraftsAccepted       uint64            `json:"mtp_drafts_accepted,omitempty"`

	PrefillSecondsHist   Histogram `json:"-"`
	PrefillTokensHist    Histogram `json:"-"`
	ModelLoadSecondsHist Histogram `json:"-"`
}

// SessionTotals holds running token and timing totals for one session in the bounded ring.
type SessionTotals struct {
	SessionID      string    `json:"session_id"`
	Model          string    `json:"model"`
	Requests       uint64    `json:"requests"`
	PromptTokens   uint64    `json:"prompt_tokens"`
	CachedTokens   uint64    `json:"cached_tokens"`
	PrefillTokens  uint64    `json:"prefill_tokens"`
	PrefillSeconds float64   `json:"prefill_seconds"`
	DecodeTokens   uint64    `json:"decode_tokens"`
	DecodeSeconds  float64   `json:"decode_seconds"`
	LastSeen       time.Time `json:"last_seen"`
}

// LastTurn summarizes the most recent completed request for quick debugging.
type LastTurn struct {
	Model            string  `json:"model"`
	Reason           string  `json:"reason"`
	TimestampSeconds float64 `json:"timestamp_seconds"`
	PromptTokens     int     `json:"prompt_tokens"`
	CachedTokens     int     `json:"cached_tokens"`
	PrefillTokens    int     `json:"prefill_tokens"`
	PrefillSeconds   float64 `json:"prefill_seconds"`
	DecodeTokens     int     `json:"decode_tokens"`
	DecodeSeconds    float64 `json:"decode_seconds"`
	ModelLoadSeconds float64 `json:"model_load_seconds"`
}

// LivePrefill is the in-flight prompt reading state reported by an active runner.
type LivePrefill struct {
	Model       string    `json:"model,omitempty"`
	Active      bool      `json:"active"`
	TokensDone  int       `json:"tokens_done"`
	Remaining   int       `json:"tokens_remaining"`
	ElapsedSec  float64   `json:"elapsed_seconds"`
	SpeedTPS    float64   `json:"tokens_per_second"`
	UpdatedAt   time.Time `json:"updated_at"`
}

// LiveDecode is the in-flight generation state reported by an active runner.
type LiveDecode struct {
	Model      string    `json:"model,omitempty"`
	Active     bool      `json:"active"`
	TokensDone int       `json:"tokens_done"`
	ElapsedSec float64   `json:"elapsed_seconds"`
	SpeedTPS   float64   `json:"tokens_per_second"`
	UpdatedAt  time.Time `json:"updated_at"`
}

// RunnerSnapshot is the JSON payload returned by a runner subprocess's loopback GET /metrics.
type RunnerSnapshot struct {
	Prefill                 *LivePrefill `json:"prefill,omitempty"`
	Decode                  *LiveDecode  `json:"decode,omitempty"`
	HostCacheSaves          uint64       `json:"host_cache_saves,omitempty"`
	HostCacheSavedBytes     uint64       `json:"host_cache_saved_bytes,omitempty"`
	HostCacheLoads          uint64       `json:"host_cache_loads,omitempty"`
	HostCacheRestoredTokens uint64       `json:"host_cache_restored_tokens,omitempty"`
	HostCacheUsedBytes      uint64       `json:"host_cache_used_bytes,omitempty"`
	MTPDraftsProposed       uint64       `json:"mtp_drafts_proposed,omitempty"`
	MTPDraftsAccepted       uint64       `json:"mtp_drafts_accepted,omitempty"`
}

type runnerWatermark struct {
	hostCacheSaves          uint64
	hostCacheSavedBytes     uint64
	hostCacheLoads          uint64
	hostCacheRestoredTokens uint64
	mtpDraftsProposed       uint64
	mtpDraftsAccepted       uint64
}

type modelEntry struct {
	requests                uint64
	requestsByReason        map[string]uint64
	promptTokens            uint64
	cachedTokens            uint64
	prefillTokens           uint64
	prefillSeconds          float64
	decodeTokens            uint64
	decodeSeconds           float64
	rereads                 uint64
	rereadSeconds           float64
	modelLoads              uint64
	clientAborts            uint64
	hostCacheSaves          uint64
	hostCacheSavedBytes     uint64
	hostCacheLoads          uint64
	hostCacheRestoredTokens uint64
	hostCacheUsedBytes      uint64
	mtpDraftsProposed       uint64
	mtpDraftsAccepted       uint64

	prefillSecondsHist   *Histogram
	prefillTokensHist    *Histogram
	modelLoadSecondsHist *Histogram
}

// StoreSnapshot is an immutable, deterministically ordered view of Store.
type StoreSnapshot struct {
	Models   []ModelTotals   `json:"models"`
	Sessions []SessionTotals `json:"sessions"`
	LastTurn *LastTurn       `json:"last_turn,omitempty"`
}

// Store holds server-lifetime per-model counters/histograms and a bounded session ring.
type Store struct {
	mu           sync.Mutex
	maxSessions  int
	rereadTokens int
	models       map[string]*modelEntry
	sessions     map[string]*SessionTotals
	watermarks   map[uint64]*runnerWatermark
	lastTurn     *LastTurn
}

// NewStore creates a Store with bounded session tracking.
func NewStore(maxSessions int) *Store {
	if maxSessions <= 0 {
		maxSessions = DefaultMaxSessions
	}
	return &Store{
		maxSessions:  maxSessions,
		rereadTokens: DefaultRereadTokens,
		models:       make(map[string]*modelEntry),
		sessions:     make(map[string]*SessionTotals),
		watermarks:   make(map[uint64]*runnerWatermark),
	}
}

func (s *Store) modelLocked(name string) *modelEntry {
	if name == "" {
		name = "unknown"
	}
	e, ok := s.models[name]
	if !ok {
		e = &modelEntry{
			requestsByReason:     make(map[string]uint64),
			prefillSecondsHist:   newHistogram(PrefillSecondsBuckets),
			prefillTokensHist:    newHistogram(PrefillTokensBuckets),
			modelLoadSecondsHist: newHistogram(ModelLoadSecondsBuckets),
		}
		s.models[name] = e
	}
	return e
}

// RecordCompletion folds one completed request into per-model and per-session totals.
func (s *Store) RecordCompletion(ev CompletionEvent) {
	if s == nil {
		return
	}
	model := ev.Model
	if model == "" {
		model = "unknown"
	}
	reason := ev.Reason
	if reason == "" {
		reason = "closed"
	}
	prompt := max(0, ev.PromptTokens)
	cached := min(max(0, ev.CachedTokens), prompt)
	prefill := ev.PrefillTokens
	if prefill <= 0 && prompt > cached {
		prefill = prompt - cached
	}
	if prefill < 0 {
		prefill = 0
	}
	decode := max(0, ev.DecodeTokens)
	prefillSec := max(0.0, ev.PrefillDuration.Seconds())
	decodeSec := max(0.0, ev.DecodeDuration.Seconds())
	loadSec := max(0.0, ev.LoadDuration.Seconds())
	now := ev.CompletedAt
	if now.IsZero() {
		now = time.Now()
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	m := s.modelLocked(model)
	m.requests++
	m.requestsByReason[reason]++
	m.promptTokens += uint64(prompt)
	m.cachedTokens += uint64(cached)
	m.prefillTokens += uint64(prefill)
	m.prefillSeconds += prefillSec
	m.decodeTokens += uint64(decode)
	m.decodeSeconds += decodeSec
	if prefill >= s.rereadTokens {
		m.rereads++
		m.rereadSeconds += prefillSec
	}
	m.prefillSecondsHist.Observe(prefillSec)
	m.prefillTokensHist.Observe(float64(prefill))

	s.lastTurn = &LastTurn{
		Model:            model,
		Reason:           reason,
		TimestampSeconds: float64(now.UnixNano()) / 1e9,
		PromptTokens:     prompt,
		CachedTokens:     cached,
		PrefillTokens:    prefill,
		PrefillSeconds:   prefillSec,
		DecodeTokens:     decode,
		DecodeSeconds:    decodeSec,
		ModelLoadSeconds: loadSec,
	}

	if ev.SessionID != "" {
		sess, ok := s.sessions[ev.SessionID]
		if !ok {
			if len(s.sessions) >= s.maxSessions {
				s.evictOldestSessionLocked()
			}
			sess = &SessionTotals{SessionID: ev.SessionID}
			s.sessions[ev.SessionID] = sess
		}
		sess.Model = model
		sess.Requests++
		sess.PromptTokens += uint64(prompt)
		sess.CachedTokens += uint64(cached)
		sess.PrefillTokens += uint64(prefill)
		sess.PrefillSeconds += prefillSec
		sess.DecodeTokens += uint64(decode)
		sess.DecodeSeconds += decodeSec
		sess.LastSeen = now
	}
}

func (s *Store) evictOldestSessionLocked() {
	var oldestKey string
	var oldestTime time.Time
	first := true
	for k, v := range s.sessions {
		if first || v.LastSeen.Before(oldestTime) {
			oldestKey = k
			oldestTime = v.LastSeen
			first = false
		}
	}
	if !first {
		delete(s.sessions, oldestKey)
	}
}

// RecordModelLoad records a successful runner load and its duration.
func (s *Store) RecordModelLoad(model string, d time.Duration) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	m := s.modelLocked(model)
	m.modelLoads++
	m.modelLoadSecondsHist.Observe(max(0.0, d.Seconds()))
}

// RecordClientAbort increments the per-model client abort counter.
func (s *Store) RecordClientAbort(model string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.modelLocked(model).clientAborts++
}

// ObserveRunner folds a runner instance's lifetime counters into the store's
// permanent monotonic per-model counters using a per-runner high-water mark so
// repeated scrapes never double-count and runner unloads never reset totals.
func (s *Store) ObserveRunner(runnerID uint64, model string, snap RunnerSnapshot) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	m := s.modelLocked(model)
	wm, ok := s.watermarks[runnerID]
	if !ok {
		wm = &runnerWatermark{}
		s.watermarks[runnerID] = wm
	}

	if snap.HostCacheSaves > wm.hostCacheSaves {
		m.hostCacheSaves += snap.HostCacheSaves - wm.hostCacheSaves
		wm.hostCacheSaves = snap.HostCacheSaves
	}
	if snap.HostCacheSavedBytes > wm.hostCacheSavedBytes {
		m.hostCacheSavedBytes += snap.HostCacheSavedBytes - wm.hostCacheSavedBytes
		wm.hostCacheSavedBytes = snap.HostCacheSavedBytes
	}
	if snap.HostCacheLoads > wm.hostCacheLoads {
		m.hostCacheLoads += snap.HostCacheLoads - wm.hostCacheLoads
		wm.hostCacheLoads = snap.HostCacheLoads
	}
	if snap.HostCacheRestoredTokens > wm.hostCacheRestoredTokens {
		m.hostCacheRestoredTokens += snap.HostCacheRestoredTokens - wm.hostCacheRestoredTokens
		wm.hostCacheRestoredTokens = snap.HostCacheRestoredTokens
	}
	if snap.MTPDraftsProposed > wm.mtpDraftsProposed {
		m.mtpDraftsProposed += snap.MTPDraftsProposed - wm.mtpDraftsProposed
		wm.mtpDraftsProposed = snap.MTPDraftsProposed
	}
	if snap.MTPDraftsAccepted > wm.mtpDraftsAccepted {
		m.mtpDraftsAccepted += snap.MTPDraftsAccepted - wm.mtpDraftsAccepted
		wm.mtpDraftsAccepted = snap.MTPDraftsAccepted
	}
	if snap.HostCacheUsedBytes > 0 || m.hostCacheUsedBytes > 0 {
		m.hostCacheUsedBytes = snap.HostCacheUsedBytes
	}
}

// DropRunner releases the high-water tracking entry after a runner unloads.
func (s *Store) DropRunner(runnerID uint64) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.watermarks, runnerID)
}

// Snapshot returns a deep copy of all per-model and per-session totals.
func (s *Store) Snapshot() StoreSnapshot {
	if s == nil {
		return StoreSnapshot{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	modelNames := make([]string, 0, len(s.models))
	for name := range s.models {
		modelNames = append(modelNames, name)
	}
	sort.Strings(modelNames)

	models := make([]ModelTotals, 0, len(modelNames))
	for _, name := range modelNames {
		e := s.models[name]
		reasons := make(map[string]uint64, len(e.requestsByReason))
		for k, v := range e.requestsByReason {
			reasons[k] = v
		}
		models = append(models, ModelTotals{
			Model:                   name,
			Requests:                e.requests,
			RequestsByReason:        reasons,
			PromptTokens:            e.promptTokens,
			CachedTokens:            e.cachedTokens,
			PrefillTokens:           e.prefillTokens,
			PrefillSeconds:          e.prefillSeconds,
			DecodeTokens:            e.decodeTokens,
			DecodeSeconds:           e.decodeSeconds,
			Rereads:                 e.rereads,
			RereadSeconds:           e.rereadSeconds,
			ModelLoads:              e.modelLoads,
			ClientAborts:            e.clientAborts,
			HostCacheSaves:          e.hostCacheSaves,
			HostCacheSavedBytes:     e.hostCacheSavedBytes,
			HostCacheLoads:          e.hostCacheLoads,
			HostCacheRestoredTokens: e.hostCacheRestoredTokens,
			HostCacheUsedBytes:      e.hostCacheUsedBytes,
			MTPDraftsProposed:       e.mtpDraftsProposed,
			MTPDraftsAccepted:       e.mtpDraftsAccepted,
			PrefillSecondsHist:      e.prefillSecondsHist.clone(),
			PrefillTokensHist:       e.prefillTokensHist.clone(),
			ModelLoadSecondsHist:    e.modelLoadSecondsHist.clone(),
		})
	}

	sessions := make([]SessionTotals, 0, len(s.sessions))
	for _, sess := range s.sessions {
		sessions = append(sessions, *sess)
	}
	sort.Slice(sessions, func(i, j int) bool {
		if !sessions[i].LastSeen.Equal(sessions[j].LastSeen) {
			return sessions[i].LastSeen.After(sessions[j].LastSeen)
		}
		return sessions[i].SessionID < sessions[j].SessionID
	})

	var lt *LastTurn
	if s.lastTurn != nil {
		cp := *s.lastTurn
		lt = &cp
	}

	return StoreSnapshot{
		Models:   models,
		Sessions: sessions,
		LastTurn: lt,
	}
}
