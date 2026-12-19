---
type: regex
pattern: '"content":\s*"(?:[^"\\]|\\.)*?(?:<tool_call>|</tool_call>|<\|tool_call>|<tool_call\|>|<\|tool_call_start\|>|<\|tool_call_end\|>|<\|content_invoke_tool|<start_function_call>|<end_function_call>|<\|message_tool\|>|\[TOOL_CALLS\]|<\|python_tag\|>|\\"name\\":\s*\\"list_projects)'
match: not_contains
target: { source: file, path: rounds.json }
weight: 1
---

Verify that the tool call is returned in `tool_calls` with no call text left in the content.

Second half: no round's content holds a call's markup or its JSON.
