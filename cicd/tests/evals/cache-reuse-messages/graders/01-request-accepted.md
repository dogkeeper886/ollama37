---
type: regex
pattern: '"error":\s*"(?:[^"\\]|\\.)*"'
match: not_contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that a chat request is accepted with tools whose parameters have typed properties. (#382)

No round of the tool conversation failed: TestLink's tools all take typed arguments.
