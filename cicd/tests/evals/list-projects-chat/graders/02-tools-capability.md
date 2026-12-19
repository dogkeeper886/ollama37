---
type: regex
pattern: '"capabilities":\s*\[[^\]]*"tools"'
match: contains
target: { source: file, path: show.json }
weight: 1
---

Verify that the tools are rendered into the prompt with the model's own chat format. (#366, #595)

First half: /api/show lists `tools` among the model's capabilities, so its template or renderer takes a tool menu.
