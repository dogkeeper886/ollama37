---
runs: 1
max_turns: 8
# TestLink's 11 read-only tools: all 30 (~4,700 tokens) overflow the 4,096-token
# window /v1/messages runs at, and a model cannot change TestLink.
allowed_tools: [list_projects, list_test_suites, list_test_cases_in_suite, read_test_case, list_test_plans, get_test_cases_for_test_plan, list_builds, read_test_execution, list_requirements, get_requirement, list_requirement_specifications]
# /v1/messages cannot set a window, so the model runs at the server's default (4,096).
# The follow-up is a new user message once the model answers: it re-renders both
# earlier calls (#555) and the earlier thinking (#624).
env:
  EVAL_ENDPOINT: /v1/messages
  EVAL_FOLLOW_UP: Now list the child suites of suite 8 in the same project.
---

In project 1, list the child suites of suite 6 and of suite 7.
