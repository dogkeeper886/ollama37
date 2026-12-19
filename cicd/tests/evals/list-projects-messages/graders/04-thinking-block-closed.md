---
type: regex
pattern: '"type":"content_block_start"[^\n]*\n(?:[^\n]*"type":"(?:content_block_delta|ping)"[^\n]*\n)*[^\n]*"type":"(?:content_block_start|message_delta|message_stop)"'
match: not_contains
target: { source: file, path: stream.jsonl }
weight: 1
---

Verify that the thinking block is closed with a turn that goes from thinking straight to a tool call on `/v1/messages`. (#605)

Every content block in the stream closes before the next one opens or the message ends.
