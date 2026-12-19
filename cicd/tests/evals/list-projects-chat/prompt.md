---
runs: 1
max_turns: 5
# TestLink's 11 read-only tools: all 30 (~4,700 tokens) overflow the 4,096-token
# window /v1/messages runs at, and a model cannot change TestLink.
allowed_tools: [list_projects, list_test_suites, list_test_cases_in_suite, read_test_case, list_test_plans, get_test_cases_for_test_plan, list_builds, read_test_execution, list_requirements, get_requirement, list_requirement_specifications]
env:
  EVAL_ENDPOINT: /api/chat
  EVAL_NUM_CTX: "8192"
---

List the projects.
