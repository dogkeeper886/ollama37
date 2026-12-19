---
type: regex
pattern: '"content":\s*"(?:[^"\\]|\\.)*?(?:tool_response|<\|im_start\|>|<\|im_end\|>|<\|turn>|<turn\|>|<start_of_turn>|<end_of_turn>|<\|start_header_id\|>|<\|eot_id\|>|<end_function_response>|<\|content_tool_error\|>)'
match: not_contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that generation is stopped at the tool call with the model's end-of-call token. (#600)

No round's content holds a chat-format control token: a model that runs past its call writes the tool's response marker, then invents the result.
