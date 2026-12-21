"""Progress bars for every v3 run (bank on F1/F2, scoring here, Neon tries) and one status view of all of them.

    from progress import Bar;  bar = Bar("F1 bank", total);  bar.step(i)        # prints a bar line every ~2 %
    python progress.py status                                                    # bars for everything running
"""
import glob, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "runs", "logs")


def bar_text(label, done, total, t0, width=24, extra=""):
    frac = 0 if total <= 0 else min(1.0, done / total)
    fill = int(round(frac * width))
    el = time.time() - t0
    eta = (el / done * (total - done)) if done else 0
    fmt = lambda s: f"{int(s // 60)}m{int(s % 60):02d}s"
    return (f"[{label}] {'█' * fill}{'░' * (width - fill)} {100 * frac:5.1f}%  {done}/{total}  "
            f"elapsed {fmt(el)}  ETA {fmt(eta)}{('  ' + extra) if extra else ''}")


class Bar:
    def __init__(self, label, total, every=0.02, stream=None):
        self.label, self.total, self.t0 = label, total, time.time()
        self.next, self.every, self.stream = 0, max(1, int(total * every)), stream or sys.stdout

    def step(self, done, extra=""):
        if done >= self.next or done == self.total:
            print(bar_text(self.label, done, self.total, self.t0, extra=extra), file=self.stream, flush=True)
            self.next = done + self.every


def status():
    """Last bar line of every log in runs/logs (bank jobs, Neon tries, scoring)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        txt = open(f, encoding="utf-8", errors="replace").read()
        bars = re.findall(r"^\[.*?\] [█░]+ .*$", txt, re.M)
        state = "done" if re.search(r"^(EXIT 0|done|.* done \()", txt, re.M) else ("FAILED" if "EXIT 1" in txt or "ผิดพลาด" in txt else "running")
        rows.append((os.path.basename(f)[:-4], state, bars[-1] if bars else "(no progress yet)"))
    for name, state, b in rows:
        print(f"{name:22s} {state:8s} {b}")


if __name__ == "__main__":
    if sys.argv[1:] == ["status"]:
        status()
