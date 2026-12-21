#!/usr/bin/env bash
# Neon read-only review: agy may never exit -> killed 60 s after END OF REPORT (or 25 min); writes a progress bar log.
set -uo pipefail
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$1; PF=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); MODEL=${3:-gemini-4-neon-xhigh}; NAME=${4:-review}
SET=$(mktemp --suffix=.json)
printf '{"permissions":{"allow":["read_file(C:\\\\Users\\\\zcban\\\\SIITecHA_diNOO\\\\round2)"]}}\n' > "$SET"
cd /c/Users/zcban/SIITecHA_diNOO/round2
/c/Users/zcban/AppData/Local/agy/bin/agy.exe -p "$(cat "$PF")" --model "$MODEL" --settings "$(cygpath -w "$SET")" --print-timeout 1500s > "$OUT" 2> "$OUT.err" &
APID=$!
kill_agy() { WP=$(cat /proc/$APID/winpid 2>/dev/null || true); kill -9 "$APID" 2>/dev/null || true
             [ -n "$WP" ] && taskkill //F //T //PID "$WP" > /dev/null 2>&1 || true; }
START=$(date +%s); SEEN=0; LOG=$HERE/runs/logs/neon_$NAME.log
while kill -0 "$APID" 2>/dev/null; do
  NOW=$(date +%s)
  if grep -q 'END OF REPORT' "$OUT" 2>/dev/null; then
    [ "$SEEN" -eq 0 ] && SEEN=$NOW
    if [ $((NOW - SEEN)) -ge 60 ]; then kill_agy; break; fi
  fi
  if [ $((NOW - START)) -ge 1500 ]; then echo "ran 1500 s: killed" >> "$OUT.err"; kill_agy; break; fi
  sleep 5
  if [ $(( (NOW - START) % 30 )) -lt 5 ]; then
    python -c "import sys,time;sys.path.insert(0,r'$(cygpath -w "$HERE")');from progress import bar_text;print(bar_text('neon $NAME',$((NOW-START)),1500,time.time()-$((NOW-START)),extra='(read-only review; ends at END OF REPORT)'))" >> "$LOG"
  fi
done
wait "$APID" 2>/dev/null || true
echo "$NAME done ($(( $(date +%s) - START )) s)" >> "$LOG"
