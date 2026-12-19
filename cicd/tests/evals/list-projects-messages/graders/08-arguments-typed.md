---
type: regex
pattern: '"schemaErrors":\s*\[\s*"'
match: not_contains
target: { source: file, path: tool_calls.json }
weight: 1
---

Verify that the arguments are typed as the tool's schema declares with each tool call.

No call has a required argument missing or a typed argument of another JSON type.
