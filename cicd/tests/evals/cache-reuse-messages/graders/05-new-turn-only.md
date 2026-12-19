---
type: regex
pattern: '"newTurnOnly":\s*true'
match: contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that only the new turn is prefilled with each round after a tool call. (#555, #624)

Each request after the first prefilled, by the server's log, no more than its prompt beyond the previous request's, or, at the follow-up, beyond the first question's (`reuse` in rounds.json).
