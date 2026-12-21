#!/usr/bin/env bash
# Visual round: sheets of BASE's wrong pictures -> Hydrogen xhigh looks at them -> Neon xhigh fixes from Hydrogen's
# findings and reports back -> scored.   usage: visual_round.sh BASE_FOLDER ID
set -uo pipefail
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd); BASE=$(cd "$1" && pwd); ID=$2; PY=/c/Users/zcban/siitec-venv/Scripts/python.exe
cd "$HERE"
[ -f "$BASE/report.md" ] || "$PY" -X utf8 loop.py score "$BASE" --report "$BASE/report.md" > /dev/null
"$PY" -X utf8 sheets.py "$BASE" --per 10 > /dev/null 2>&1
mkdir -p "$HERE/runs/visual"
python - "$HERE/hydro_visual_brief.md" "$(cygpath -w "$BASE/visual")" "$(cygpath -w "$BASE")" > "$HERE/runs/visual/${ID}_hydro_prompt.md" <<'PY'
import sys
print(open(sys.argv[1], encoding="utf-8").read().replace("{VISUAL}", sys.argv[2]).replace("{BASE}", sys.argv[3]))
PY
"$HERE/review_run.sh" "$HERE/runs/visual/${ID}_hydrogen.md" "$HERE/runs/visual/${ID}_hydro_prompt.md" gemini-4-hydrogen-xhigh "hydro_visual_$ID"
{ echo "A vision expert (Gemini Hydrogen) looked at pictures of this version's wrong decisions. Its findings:"; echo;
  sed '/END OF REPORT/,$d' "$HERE/runs/visual/${ID}_hydrogen.md"; echo;
  echo "Implement the fixes you agree with (most points first). Before NEW_WORDS / SUMMARY, write a section"
  echo "'REPORT:' with one line per Hydrogen finding: done / partly / not done, and why."; } > "$HERE/focus/${ID}.md"
cp "$BASE/report.md" "$BASE/report.md" 2>/dev/null
"$HERE/neon_try.sh" "$ID" "$BASE" "$HERE/focus/${ID}.md"
MISSING=$("$PY" -X utf8 loop.py missing "$HERE/try/$ID")
echo "new wordings needing a GPU run: $MISSING"
[ "$MISSING" = "[]" ] && "$PY" -X utf8 loop.py score "$HERE/try/$ID" --report "$HERE/try/$ID/score_report.md" 2>/dev/null | tail -n 5
