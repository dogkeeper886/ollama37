---
type: regex
pattern: '"newTurnOnly":\s*true'
match: contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that only the new turn is prefilled with each round after a tool call. (#555, #624)

Each round after the first prefilled fewer tokens than the first: the earlier turns came from the cache.
