"""Team PC: sync the chat with the friend machines, then download every picture posted to #captures into dino/captures/.

    python -X utf8 dino\\pull_captures.py            (any Python that can import the bridge: no OWLv2 needed)
"""
import os
import sys

BRIDGE = r"C:\Users\zcban\siitec-gpu-bridge"
sys.path.insert(0, BRIDGE)
import bridge as b  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "captures")


def main():
    os.makedirs(OUT, exist_ok=True)
    s = b.load_settings()
    for m in b.machines(s):
        if m.ip == "local":
            continue
        try:
            r = b.chat_sync_machine(m, s=s)
            print(f"sync {m.name}: got {r.get('pulled', 0)} messages")
        except b.BridgeError as e:                     # paused / off: say so once, no retry loop (AI_GUIDE rule 6)
            print(f"sync {m.name}: failed ({e})")
    new = 0
    for msg in b.chat_messages(channel="captures", limit=100000):
        for f in msg.get("files") or []:
            name = os.path.basename(f.get("name", ""))
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            dst = os.path.join(OUT, name)
            if os.path.exists(dst):                    # same name from two PCs: keep both
                stem, ext = os.path.splitext(name)
                sender = "".join(ch for ch in msg.get("sender", "x") if ch.isalnum())[:12]
                dst = os.path.join(OUT, f"{stem}_{sender}{ext}")
                if os.path.exists(dst):
                    continue
            p = b.chat_pull_file(f["id"], OUT)
            if os.path.abspath(p) != os.path.abspath(dst):
                os.replace(p, dst)
            new += 1
            print("got", os.path.basename(dst))
    print(f"{new} new pictures in {OUT}")


if __name__ == "__main__":
    main()
