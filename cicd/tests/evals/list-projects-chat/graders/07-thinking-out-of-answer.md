---
type: regex
pattern: '"content":\s*"(?:[^"\\]|\\.)*?(?:<think>|</think>|<\|channel>|<channel\|>|<\|channel\|>|<\|content_thinking\|>)'
match: not_contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that the thinking is kept out of the answer with a thinking model. (#595)

No round's content holds a thinking marker: the parser moved the thinking to its own field.
