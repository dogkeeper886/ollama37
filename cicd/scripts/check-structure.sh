#!/usr/bin/env bash
# The structure #542 relies on, checked without a GPU:
#   1. Only cicd/tests/lib/ollama.ts imports the `ollama` client or names an
#      Ollama endpoint, so every model reply goes through the check and the judge.
#   2. No test script holds prompt or judge text: they live in prompts.yaml.
#   3. cicd/models.jsonld is a valid Schema.org JSON-LD catalog whose model IDs,
#      tags, and sets are consistent and cover launches.json and prompts.yaml (#723).
# Exit 1 with each offender named.
set -uo pipefail
cd "$(dirname "$0")/../tests"
failed=0

# `import type` brings in types only and cannot call anything. Any other import
# of the client -- single or double quotes, static, dynamic or require -- counts.
offenders=$(grep -rnE "(from|import\(|require\()[[:space:]]*['\"]ollama['\"]|/api/(generate|chat)\b|new Ollama\(" --include='*.ts' . \
  | grep -v '^./node_modules/' | grep -v '^./lib/ollama.ts:' | grep -v '^./canary/' | grep -v 'import type ')
if [ -n "$offenders" ]; then
  echo "FAIL  only lib/ollama.ts may call the model; also calling it:"; echo "$offenders" | sed 's/^/        /'; failed=1
else
  echo "ok    only lib/ollama.ts calls the model"
fi

# A test script sends prompts by name (mcp-eval.ts sends evals/<case>/prompt.md).
# Prompt or judge text in one -- a question
# (a word straight before "?", then a space or a closing quote; a ternary has a
# space before its "?", an optional field a colon after it), "yes or no", or an
# instruction like "Reply with ..." -- means
# text escaped prompts.yaml. `??` and `?.` are operators, removed from each line
# before the search so a prompt sharing a line with one is still found.
offenders=$(grep -nE '.' models.ts throughput.ts launches.ts mcp-eval.ts pipeline.ts lib/*.ts \
  | grep -v '^lib/prompts.ts:' | grep -vE '^[^:]+:[0-9]+:[[:space:]]*(//|\*|/\*)' \
  | sed -E 's/\?\?|\?\././g' \
  | grep -E "[[:alnum:]]\?([[:space:]]|['\"\`])|yes or no|['\"\`](Reply|Answer|Respond) with" )
if [ -n "$offenders" ]; then
  echo "FAIL  prompt or judge text outside prompts.yaml:"; echo "$offenders" | sed 's/^/        /'; failed=1
else
  echo "ok    no prompt or judge text outside prompts.yaml"
fi

if python3 - <<'PY'
import json, re, sys

errors = []
with open("../models.jsonld", "r", encoding="utf-8") as f:
    doc = json.load(f)

if doc.get("@context") != "https://schema.org":
    errors.append("@context must be 'https://schema.org'")
graph = doc.get("@graph")
if not isinstance(graph, list):
    errors.append("@graph must be a list")
    graph = []

has_tag_set = False
tags = {}
term_codes = set()
raw_models = None
raw_sets = {}

for node in graph:
    if not isinstance(node, dict):
        errors.append("non-object entry in @graph")
        continue
    nid = node.get("@id")
    ntype = node.get("@type")
    if nid == "#tags" and ntype == "DefinedTermSet":
        has_tag_set = True
    elif ntype == "DefinedTerm":
        code = node.get("termCode")
        if not nid or not code:
            errors.append("DefinedTerm missing @id or termCode: %r" % (node,))
        elif nid in tags or code in term_codes:
            errors.append("duplicate tag %s (%s)" % (nid, code))
        else:
            tags[nid] = code
            term_codes.add(code)
        in_set = node.get("inDefinedTermSet")
        if not isinstance(in_set, dict) or in_set.get("@id") != "#tags":
            errors.append("tag %s missing inDefinedTermSet @id '#tags'" % nid)
    elif nid == "#models" and ntype == "ItemList":
        raw_models = node.get("itemListElement")
    elif isinstance(nid, str) and nid.startswith("#set/") and ntype == "ItemList":
        raw_sets[nid[len("#set/"):]] = node.get("itemListElement")

if not has_tag_set:
    errors.append("missing #tags DefinedTermSet")

models_by_id = {}
models_by_ident = {}
mem_re = re.compile(r"^[0-9]+(?:\.[0-9]+)? GiB$")

if not isinstance(raw_models, list):
    errors.append("missing #models ItemList")
else:
    for m in raw_models:
        if not isinstance(m, dict) or m.get("@type") != "SoftwareApplication":
            errors.append("invalid model node in #models: %r" % (m,))
            continue
        mid = m.get("@id")
        ident = m.get("identifier")
        fsize = m.get("fileSize")
        mem = m.get("memoryRequirements")
        about = m.get("about")
        if not mid or not ident or not fsize or not mem:
            errors.append("model missing required field (@id/identifier/fileSize/memoryRequirements): %r" % (m,))
            continue
        if mid in models_by_id or ident in models_by_ident:
            errors.append("duplicate model %s (%s)" % (mid, ident))
        models_by_id[mid] = ident
        models_by_ident[ident] = mid
        if not mem_re.match(mem):
            errors.append("model %s has invalid memoryRequirements %r" % (ident, mem))
        if not isinstance(about, list) or not about:
            errors.append("model %s must have at least one 'about' tag" % ident)
        else:
            for ref in about:
                tid = ref.get("@id") if isinstance(ref, dict) else None
                if tid not in tags:
                    errors.append("model %s references unknown tag %r" % (ident, tid))

required_sets = ("core", "coverage", "throughput", "mcp", "retired")
sets = {}
for sname in required_sets:
    elems = raw_sets.get(sname)
    if not isinstance(elems, list):
        errors.append("missing #set/%s ItemList" % sname)
        sets[sname] = set()
        continue
    seen = set()
    for ref in elems:
        mid = ref.get("@id") if isinstance(ref, dict) else None
        if mid not in models_by_id:
            errors.append("#set/%s references unknown model %r" % (sname, mid))
        elif mid in seen:
            errors.append("#set/%s lists %s more than once" % (sname, mid))
        else:
            seen.add(mid)
    sets[sname] = seen

active = sets["core"] | sets["coverage"]
for mid in sorted(sets["core"] & sets["coverage"]):
    errors.append("model %s is in both core and coverage" % mid)
for sname in ("core", "coverage", "throughput", "mcp"):
    for mid in sorted(sets["retired"] & sets[sname]):
        errors.append("model %s is in both retired and %s" % (mid, sname))
for sname in ("throughput", "mcp"):
    for mid in sorted(sets[sname] - active):
        errors.append("model %s in #set/%s is not in core or coverage" % (mid, sname))
for mid in sorted(set(models_by_id.keys()) - (active | sets["retired"])):
    errors.append("model %s is not assigned to core, coverage, or retired" % mid)

with open("launches.json", "r", encoding="utf-8") as f:
    launches = json.load(f)
for ident in sorted(launches.keys()):
    if ident not in models_by_ident:
        errors.append("launches.json key %r is missing from cicd/models.jsonld" % ident)

with open("prompts.yaml", "r", encoding="utf-8") as f:
    for line in f:
        m = re.match(r"^\s*models:\s*\[([^\]]+)\]", line)
        if m:
            for raw in m.group(1).split(","):
                ident = raw.strip().strip('"').strip("'")
                if ident and ident not in models_by_ident:
                    errors.append("prompts.yaml model %r is missing from cicd/models.jsonld" % ident)

if errors:
    for e in errors:
        print("        " + e)
    sys.exit(1)
PY
then
  echo "ok    models.jsonld catalog is valid and matches launches.json and prompts.yaml"
else
  echo "FAIL  models.jsonld catalog check failed"
  failed=1
fi
exit $failed
