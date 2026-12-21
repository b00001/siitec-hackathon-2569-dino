"""Take test pictures with the same camera call the round-2 app uses (siitec_io.open_camera: 640 x 480, USB camera
first) and, on a friend's PC, post each one to the team chat channel #captures.

On a friend's PC: double-click CAPTURE.bat (it asks for admin once, because the bridge chat outbox in
C:\\ProgramData\\siitec-bridge\\chat\\outbox is writable by admins only; the friend window works the same way).
On the team PC:  C:\\Users\\zcban\\siitec-venv\\Scripts\\python.exe dino\\capture.py 06          (saves only)

Window keys:  Space = save (+ post to chat)   two digits = switch card number   q / Esc = quit
Pictures are named <card>_<letter>.jpg (06_a.jpg, 06_b.jpg ...): the card number tells the right answer.
Messages reach the team when the team PC syncs the chat (bridge_gui.py in Host mode, or bridge.py chat sync NAME).

Test without a camera:  python capture.py 06 --file some.jpg --chat [--outbox DIR]
"""
import argparse
import datetime
import json
import os
import shutil
import string
import sys
import time
import uuid

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "organizer")):     # siitec_io.py next to this file, or the repo layout
    if os.path.exists(os.path.join(p, "siitec_io.py")):
        sys.path.insert(0, p)
        break

OUTBOX = r"C:\ProgramData\siitec-bridge\chat\outbox"
CHANNEL = "captures"


def save_dir():
    d = os.path.join(HERE, "captures")
    try:
        os.makedirs(d, exist_ok=True)
        t = os.path.join(d, ".w")
        open(t, "w").close()
        os.remove(t)
        return d
    except OSError:                                      # folder not writable: keep them in the user's Pictures
        d = os.path.join(os.path.expanduser("~"), "Pictures", "siitec_captures")
        os.makedirs(d, exist_ok=True)
        return d


def next_name(folder, card):
    """06_a.jpg ... 06_z.jpg, then 06_aa.jpg, 06_ab.jpg ... (no limit)."""
    letters = string.ascii_lowercase
    i = 0
    while True:
        n, tag = i, ""
        while True:
            tag = letters[n % 26] + tag
            n = n // 26 - 1
            if n < 0:
                break
        p = os.path.join(folder, f"{card}_{tag}.jpg")
        if not os.path.exists(p):
            return p
        i += 1


def post_to_outbox(path, card, sender, outbox):
    """Write one chat message with the picture attached, in the friend window's outbox format."""
    ms = int(time.time() * 1000)
    mid = f"{ms:013d}-{uuid.uuid4().hex[:6]}"
    fid = datetime.datetime.now().strftime("%m%d%H%M%S") + "-" + uuid.uuid4().hex[:8]
    name = os.path.basename(path)
    fdir = os.path.join(outbox, "files", fid)
    os.makedirs(fdir, exist_ok=True)
    shutil.copy2(path, os.path.join(fdir, name))
    rec = {"id": mid, "channel": CHANNEL, "sender": sender[:32], "role": "friend",
           "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "text": f"card {card}: {name}",
           "files": [{"id": fid, "name": name, "size": os.path.getsize(path), "mime": "image/jpeg"}]}
    tmp = os.path.join(outbox, f"{mid}.json.tmp")             # the agent reads *.json: write, then rename
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(outbox, f"{mid}.json"))
    return mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("card", nargs="?", default="00", help="card number 01-20 (00 = no card / hand)")
    ap.add_argument("--camera", type=int, default=None, help="camera number (default: USB camera first, as the app)")
    ap.add_argument("--chat", action="store_true", help="post every saved picture to #captures")
    ap.add_argument("--name", default=os.environ.get("COMPUTERNAME", "friend"), help="sender name in the chat")
    ap.add_argument("--outbox", default=OUTBOX, help=argparse.SUPPRESS)
    ap.add_argument("--file", default=None, help="post this picture instead of using the camera (test)")
    a = ap.parse_args()
    card = a.card.zfill(2)
    folder = save_dir()

    if a.chat and not os.path.isdir(a.outbox):
        raise SystemExit(f"ไม่พบ {a.outbox}: เครื่องนี้ยังไม่ได้ติดตั้ง SIITec GPU Bridge (หรือยังไม่ได้เปิดแชต)")

    def keep(bgr):
        p = next_name(folder, card)
        cv2.imwrite(p, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])        # the raw frame, no text on it
        msg = "saved " + p
        if a.chat:
            try:
                post_to_outbox(p, card, a.name, a.outbox)
                msg += "  -> #captures (ถึงทีมตอนซิงก์แชต)"
            except OSError as e:
                msg += f"  -> ส่งเข้าแชตไม่ได้: {e} (เปิดด้วย CAPTURE.bat เพื่อขอสิทธิ์ admin)"
        print(msg, flush=True)

    if a.file:                                                     # no camera: test the save + chat path
        img = cv2.imread(a.file)
        if img is None:
            raise SystemExit(f"อ่านภาพไม่ได้: {a.file}")
        keep(img)
        return

    import siitec_io as sio
    cam = sio.open_camera(a.camera)
    print("camera:", getattr(cam, "name", a.camera), "| Space = save, two digits = card number, q = quit", flush=True)
    typed = ""
    try:
        while True:
            rgb = cam.read()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            view = bgr.copy()
            label = f"card {card}" + (f"  -> {typed}_" if typed else "") + f"  {rgb.shape[1]}x{rgb.shape[0]}"
            cv2.putText(view, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("capture (Space = save, q = quit)", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                keep(bgr)
            elif ord("0") <= k <= ord("9"):
                typed += chr(k)
                if len(typed) == 2:
                    card, typed = typed, ""
                    print("now card", card, flush=True)
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
