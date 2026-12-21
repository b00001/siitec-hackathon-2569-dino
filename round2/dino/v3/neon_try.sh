#!/usr/bin/env bash
# One v3 try written by Gemini Neon: copy BASE (script.py, prompts.txt, report.md) into v3/try/ID, let agy edit only that.
# usage: neon_try.sh ID BASE_FOLDER FOCUS_FILE [MODEL]
# agy may finish and never exit: killed 60 s after its SUMMARY line, or after 30 min in any case.
set -euo pipefail
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
ID=$1; BASE=$2; FOCUS=$3; MODEL=${4:-gemini-4-neon-xhigh}
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$HERE/try/$ID
mkdir -p "$DIR"
cp "$BASE/script.py" "$BASE/prompts.txt" "$DIR/"
cp "$BASE/report.md" "$DIR/report.md" 2>/dev/null || true
cp "$DIR/script.py" "$DIR/script.base.py"; cp "$DIR/prompts.txt" "$DIR/prompts.base.txt"
WIN=$(cygpath -w "$DIR"); JWIN=${WIN//\\/\\\\}
printf '{"permissions":{"allow":["read_file(C:\\\\Users\\\\zcban\\\\SIITecHA_diNOO\\\\round2)","read_file(%s)","write_file(%s)","edit_file(%s)"]}}\n' "$JWIN" "$JWIN" "$JWIN" > "$DIR/agy_settings.json"
PROMPT=$(python - "$HERE/neon_brief.md" "$FOCUS" "$WIN" <<'EOF'
import sys
b = open(sys.argv[1], encoding="utf-8").read()
f = open(sys.argv[2], encoding="utf-8").read()
print(b.replace("{FOLDER}", sys.argv[3]).replace("{FOCUS}", f))
EOF
)
cd "$DIR"
/c/Users/zcban/AppData/Local/agy/bin/agy.exe -p "$PROMPT" --model "$MODEL" --settings "$(cygpath -w "$DIR/agy_settings.json")" --print-timeout 1800s > "$DIR/agy.md" 2> "$DIR/agy.err" &
APID=$!
kill_agy() { WP=$(cat /proc/$APID/winpid 2>/dev/null || true); kill -9 "$APID" 2>/dev/null || true
             [ -n "$WP" ] && taskkill //F //T //PID "$WP" > /dev/null 2>&1 || true; }
START=$(date +%s); SEEN=0
while kill -0 "$APID" 2>/dev/null; do
  NOW=$(date +%s)
  if grep -q '^SUMMARY:' "$DIR/agy.md" 2>/dev/null; then
    [ "$SEEN" -eq 0 ] && SEEN=$NOW
    if [ $((NOW - SEEN)) -ge 60 ]; then echo "SUMMARY written but no exit within 60 s: killed" >> "$DIR/agy.err"; kill_agy; break; fi
  fi
  if [ $((NOW - START)) -ge 1800 ]; then echo "ran 1800 s: killed" >> "$DIR/agy.err"; kill_agy; break; fi
  sleep 5
  if [ $(( (NOW - START) % 30 )) -lt 5 ]; then
    python -c "import sys,time;sys.path.insert(0,r'$(cygpath -w "$HERE")');from progress import bar_text;print(bar_text('neon $ID',$((NOW-START)),1800,time.time()-$((NOW-START)),extra='(agy, max 30 min; ends at SUMMARY)'))" >> "$HERE/runs/logs/neon_$ID.log"
  fi
done
wait "$APID" 2>/dev/null || true
echo "$ID done ($(( $(date +%s) - START )) s)" >> "$HERE/runs/logs/neon_$ID.log"
echo "$ID done ($(( $(date +%s) - START )) s): $(grep -E '^(NEW_WORDS|SUMMARY):' "$DIR/agy.md" | tr '\n' ' ' | cut -c1-400)"
