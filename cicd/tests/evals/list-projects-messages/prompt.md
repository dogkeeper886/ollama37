---
runs: 1
max_turns: 5
# TestLink's 11 read-only tools: keeps the prompt compact and prevents a model
# from mutating TestLink.
allowed_tools: [list_projects, list_test_suites, list_test_cases_in_suite, read_test_case, list_test_plans, get_test_cases_for_test_plan, list_builds, read_test_execution, list_requirements, get_requirement, list_requirement_specifications]
# /v1/messages cannot set a window, so the model runs at the server's default (8,192).
env:
  EVAL_ENDPOINT: /v1/messages
---

List the projects.
