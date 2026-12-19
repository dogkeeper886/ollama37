---
type: regex
pattern: '"userTurn":\s*2'
match: contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that a new user message is sent after a tool round with thinking. (#624)

A round answered the follow-up: a template that drops earlier thinking at a new message re-renders the first exchange.
