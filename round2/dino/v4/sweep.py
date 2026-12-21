"""python sweep.py LIST.txt [JOBS]   each line: name|NAME=VALUE NAME=VALUE ...  (values as Python text)
Builds v4/try/s_<name> from v3/base_r2 and scores it with v3/loop.py; prints one line per try."""
import os, re, subprocess, sys, json
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
V3 = os.path.join(HERE, "..", "v3")
lines = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
def one(line):
    name, opts = line.split("|", 1)
    out = os.path.join(HERE, "try", "s_" + name)
    base = os.environ.get("BASE", os.path.join(V3, "base_r2"))
    args = re.findall(r"\w+=(?:\([^)]*\)|\S+)", opts)
    subprocess.run([PY, "-X", "utf8", os.path.join(HERE, "make_script.py"), base, out, *args],
                   check=True, capture_output=True)
    r = subprocess.run([PY, "-X", "utf8", "loop.py", "score", out], cwd=V3, capture_output=True, text=True, encoding="utf-8")
    keep = [l for l in r.stdout.splitlines() if re.match(r"^YIELD|^MAIN", l)]
    keep = [re.sub(r"mean |/4 per card, pictures fully right", "", l) for l in keep]
    return f"{name:10s} " + "  ".join(keep) + ("" if keep else " ERROR " + r.stderr[-300:])
with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
    for i, res in enumerate(ex.map(one, lines), 1):
        print(f"[{i}/{len(lines)}] {res}", flush=True)
