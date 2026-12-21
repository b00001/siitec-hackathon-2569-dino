#!/usr/bin/env bash
# Hydrogen checks one scored try: hydro_check.sh TRY_ID FOCUS_FILE  -> try/ID/hydrogen.md (+ progress bar log)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ID=$1; FOCUS=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
TRY=$(cygpath -w "$HERE/try/$ID")
python - "$HERE/hydro_brief.md" "$TRY" "$(cygpath -w "$FOCUS")" > "$HERE/try/$ID/hydro_prompt.md" <<'PY'
import sys
print(open(sys.argv[1], encoding="utf-8").read().replace("{TRY}", sys.argv[2]).replace("{FOCUS}", sys.argv[3]))
PY
"$HERE/review_run.sh" "$HERE/try/$ID/hydrogen.md" "$HERE/try/$ID/hydro_prompt.md" gemini-4-hydrogen-xhigh "hydro_$ID"
grep -E "^VERDICT|^NEXT" "$HERE/try/$ID/hydrogen.md" | sed "s/^/[$ID] /"
