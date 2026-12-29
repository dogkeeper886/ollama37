package common

import (
	"sync"
	"time"
)

// LivePrefillState is the JSON payload for an active prefill phase reported by a runner.
type LivePrefillState struct {
	Active     bool      `json:"active"`
	TokensDone int       `json:"tokens_done"`
	Remaining  int       `json:"tokens_remaining"`
	ElapsedSec float64   `json:"elapsed_seconds"`
	SpeedTPS   float64   `json:"tokens_per_second"`
	UpdatedAt  time.Time `json:"updated_at"`
}

// LiveDecodeState is the JSON payload for an active decode phase reported by a runner.
type LiveDecodeState struct {
	Active     bool      `json:"active"`
	TokensDone int       `json:"tokens_done"`
	ElapsedSec float64   `json:"elapsed_seconds"`
	SpeedTPS   float64   `json:"tokens_per_second"`
	UpdatedAt  time.Time `json:"updated_at"`
}

// TelemetrySnapshot is the JSON payload returned by a runner's loopback GET /metrics.
type TelemetrySnapshot struct {
	Prefill                 *LivePrefillState `json:"prefill,omitempty"`
	Decode                  *LiveDecodeState  `json:"decode,omitempty"`
	HostCacheSaves          uint64            `json:"host_cache_saves,omitempty"`
	HostCacheSavedBytes     uint64            `json:"host_cache_saved_bytes,omitempty"`
	HostCacheLoads          uint64            `json:"host_cache_loads,omitempty"`
	HostCacheRestoredTokens uint64            `json:"host_cache_restored_tokens,omitempty"`
	HostCacheUsedBytes      uint64            `json:"host_cache_used_bytes,omitempty"`
	MTPDraftsProposed       uint64            `json:"mtp_drafts_proposed,omitempty"`
	MTPDraftsAccepted       uint64            `json:"mtp_drafts_accepted,omitempty"`
}

type livePrefillEntry struct {
	tokens    int
	remaining int
	elapsed   time.Duration
	speed     float64
	updatedAt time.Time
}

type liveDecodeEntry struct {
	tokens     int
	elapsed    time.Duration
	speed      float64
	lastTokens int
	lastElap   time.Duration
	updatedAt  time.Time
}

// Telemetry tracks live in-flight progress and runner-side cache/MTP counters
// for both llamarunner and ollamarunner.
type Telemetry struct {
	mu                      sync.Mutex
	prefill                 map[int]*livePrefillEntry
	decode                  map[int]*liveDecodeEntry
	hostCacheSaves          uint64
	hostCacheSavedBytes     uint64
	hostCacheLoads          uint64
	hostCacheRestoredTokens uint64
	hostCacheUsedBytes      uint64
	mtpDraftsProposed       uint64
	mtpDraftsAccepted       uint64
}

// PrefillUpdate records live uncached prefill progress for sequence seq.
func (t *Telemetry) PrefillUpdate(seq, tokensDone, remaining int, elapsed time.Duration) {
	if t == nil || tokensDone < 0 {
		return
	}
	now := time.Now()
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.prefill == nil {
		t.prefill = make(map[int]*livePrefillEntry)
	}
	speed := rate(tokensDone, elapsed)
	if prev, ok := t.prefill[seq]; ok && tokensDone > prev.tokens && elapsed > prev.elapsed {
		speed = rate(tokensDone-prev.tokens, elapsed-prev.elapsed)
	}
	t.prefill[seq] = &livePrefillEntry{
		tokens:    tokensDone,
		remaining: max(0, remaining),
		elapsed:   max(0, elapsed),
		speed:     speed,
		updatedAt: now,
	}
}

// PrefillDone clears the active prefill state for sequence seq.
func (t *Telemetry) PrefillDone(seq int) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.prefill, seq)
}

// DecodeUpdate records live decode progress for sequence seq.
func (t *Telemetry) DecodeUpdate(seq, tokensDone int, elapsed time.Duration) {
	if t == nil || tokensDone <= 0 {
		return
	}
	now := time.Now()
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.prefill, seq)
	if t.decode == nil {
		t.decode = make(map[int]*liveDecodeEntry)
	}
	entry, ok := t.decode[seq]
	if !ok {
		entry = &liveDecodeEntry{}
		t.decode[seq] = entry
	}
	speed := rate(tokensDone, elapsed)
	// Update recent-window speed every >= 1s so single-token jitter does not spike.
	if elapsed-entry.lastElap >= time.Second && tokensDone > entry.lastTokens {
		speed = rate(tokensDone-entry.lastTokens, elapsed-entry.lastElap)
		entry.lastTokens = tokensDone
		entry.lastElap = elapsed
	} else if entry.speed > 0 && elapsed-entry.lastElap < time.Second {
		speed = entry.speed
	}
	entry.tokens = tokensDone
	entry.elapsed = max(0, elapsed)
	entry.speed = speed
	entry.updatedAt = now
}

// SeqDone clears all live phase state when a sequence terminates.
func (t *Telemetry) SeqDone(seq int) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.prefill, seq)
	delete(t.decode, seq)
}

// RecordHostCacheSave records a host-RAM prompt cache snapshot save.
func (t *Telemetry) RecordHostCacheSave(savedBytes, usedBytes uint64) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.hostCacheSaves++
	t.hostCacheSavedBytes += savedBytes
	t.hostCacheUsedBytes = usedBytes
}

// RecordHostCacheLoad records a host-RAM prompt cache snapshot restore.
func (t *Telemetry) RecordHostCacheLoad(restoredTokens int) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.hostCacheLoads++
	if restoredTokens > 0 {
		t.hostCacheRestoredTokens += uint64(restoredTokens)
	}
}

// RecordMTPDrafts records speculative MTP draft counts for a finished sequence.
func (t *Telemetry) RecordMTPDrafts(proposed, accepted int) {
	if t == nil || proposed <= 0 {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.mtpDraftsProposed += uint64(proposed)
	if accepted > 0 {
		t.mtpDraftsAccepted += uint64(accepted)
	}
}

// Snapshot returns a point-in-time view suitable for JSON serialization.
func (t *Telemetry) Snapshot() TelemetrySnapshot {
	if t == nil {
		return TelemetrySnapshot{}
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	snap := TelemetrySnapshot{
		HostCacheSaves:          t.hostCacheSaves,
		HostCacheSavedBytes:     t.hostCacheSavedBytes,
		HostCacheLoads:          t.hostCacheLoads,
		HostCacheRestoredTokens: t.hostCacheRestoredTokens,
		HostCacheUsedBytes:      t.hostCacheUsedBytes,
		MTPDraftsProposed:       t.mtpDraftsProposed,
		MTPDraftsAccepted:       t.mtpDraftsAccepted,
	}

	var latestPrefill *livePrefillEntry
	for _, p := range t.prefill {
		if latestPrefill == nil || p.updatedAt.After(latestPrefill.updatedAt) {
			latestPrefill = p
		}
	}
	if latestPrefill != nil {
		snap.Prefill = &LivePrefillState{
			Active:     true,
			TokensDone: latestPrefill.tokens,
			Remaining:  latestPrefill.remaining,
			ElapsedSec: latestPrefill.elapsed.Seconds(),
			SpeedTPS:   latestPrefill.speed,
			UpdatedAt:  latestPrefill.updatedAt,
		}
	}

	var latestDecode *liveDecodeEntry
	for _, d := range t.decode {
		if latestDecode == nil || d.updatedAt.After(latestDecode.updatedAt) {
			latestDecode = d
		}
	}
	if latestDecode != nil {
		snap.Decode = &LiveDecodeState{
			Active:     true,
			TokensDone: latestDecode.tokens,
			ElapsedSec: latestDecode.elapsed.Seconds(),
			SpeedTPS:   latestDecode.speed,
			UpdatedAt:  latestDecode.updatedAt,
		}
	}

	return snap
}
