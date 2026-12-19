---
type: tool_used
tool: list_test_suites
input_match: '"parent_suite_id"'
min: 3
weight: 1
---

Verify that the session holds calls with two arguments each, re-rendered in later requests. (#555)

The model called list_test_suites with project_id and parent_suite_id for suites 6, 7 and 8: a renderer that writes arguments in random order changes the earlier calls.
