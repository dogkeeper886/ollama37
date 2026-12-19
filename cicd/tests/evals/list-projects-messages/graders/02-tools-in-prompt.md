---
type: regex
pattern: '"toolsInPrompt":\s*true'
match: contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that the tools are rendered into the prompt with the model's own chat format. (#366, #595)

Second half: round 1 prefilled at least 10 tokens per tool more than the question alone, so the menu reached the prompt.
