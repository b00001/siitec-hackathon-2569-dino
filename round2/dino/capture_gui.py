"""SIITec round 2: a window to photograph the printed practice cards under the contest camera and post every
picture to the team chat (#captures). Same camera call as the round-2 app (siitec_io.open_camera, 640 x 480,
USB camera first), raw frames saved as <card>_<letter>.jpg.

Friend PC:  double-click CAPTURE.bat (asks for admin once: the bridge chat outbox is admin-only, like the friend window).
Test here:  python capture_gui.py --fake ..\\organizer\\pictures      (no camera: cycles the practice pictures)
"""
import argparse
import glob
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

import capture as cap

# card -> (board, what to look at) ; FOCUS = where v1 is weakest: worth the most pictures (no limit)
CARDS = {
    "01": ("US back", "NG: ชิป IC หาย"), "02": ("US back", "OK"),
    "03": ("IR", "NG: หลอด IR หาย"), "04": ("Charger", "OK"),
    "05": ("US front", "OK"), "06": ("US front", "NG: ตะแกรงหาย"),
    "07": ("US front", "NG: ตะแกรงหาย"), "08": ("IR", "OK"),
    "09": ("Charger", "NG: micro USB หาย"), "10": ("US front", "NG: ตะแกรงหาย"),
    "11": ("Charger", "OK"), "12": ("US front", "NG: ตะแกรงหาย"),
    "13": ("IR", "OK"), "14": ("US front", "OK"),
    "15": ("Charger", "NG: micro USB หาย"), "16": ("US front", "OK"),
    "17": ("Charger", "NG: micro USB หาย"), "18": ("US front", "NG: ตะแกรงหาย"),
    "19": ("Charger", "NG: micro USB หาย"), "20": ("IR", "NG: trimpot หาย"),
    "00": ("-", "ไม่มีการ์ด / มือกำลังวาง"),
}
FOCUS = {"01", "02", "04", "11", "09", "15", "17", "19", "03", "08", "13", "20"}
SHOTS = ["วางตรงกลางตามปกติ", "เลื่อนไปทางซ้าย/ขวานิดหน่อย", "เอียงการ์ด 10-15 องศา",
         "แสงต่าง: มีเงามือ / ไฟอีกดวง", "วางใหม่อีกครั้ง มุมอื่น"]
ORDER = ["01", "02", "04", "11", "09", "15", "17", "19", "03", "08", "13", "20",
         "05", "06", "07", "10", "12", "14", "16", "18", "00"]

BG, PANEL, FG, MUTED = "#1e1f22", "#2b2d31", "#f2f3f5", "#949ba4"
OKC, NGC, ACC, DONE = "#23a55a", "#da373c", "#5865f2", "#3ba55d"


class FakeCam:
    """--fake DIR: no camera, show the pictures of DIR one after another (to try the window)."""

    def __init__(self, folder):
        self.files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
        self.i, self.t, self.name = 0, time.time(), f"fake: {folder}"

    def read(self):
        if time.time() - self.t > 2:
            self.i, self.t = (self.i + 1) % len(self.files), time.time()
        return cv2.cvtColor(cv2.imread(self.files[self.i]), cv2.COLOR_BGR2RGB)

    def close(self):
        pass


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.folder = cap.save_dir()
        self.card = "01"
        self.frame = None
        self.cam = None
        self.q = queue.Queue()
        self.alive = True

        root.title("SIITec round 2 · ถ่ายการ์ดทดสอบ → #captures")
        root.configure(bg=BG)
        root.geometry("1180x700")
        root.minsize(1000, 620)
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("TFrame", background=BG)

        left = tk.Frame(root, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(12, 6), pady=12)
        right = tk.Frame(root, bg=PANEL, width=420)
        right.pack(side="right", fill="y", padx=(6, 12), pady=12)
        right.pack_propagate(False)

        # ---- left: camera + capture
        top = tk.Frame(left, bg=BG)
        top.pack(fill="x")
        self.cam_lbl = tk.Label(top, text="● กำลังเปิดกล้อง...", bg=BG, fg="#f0b232", font=("Leelawadee UI", 10))
        self.cam_lbl.pack(side="left")
        self.chat_lbl = tk.Label(top, bg=BG, font=("Leelawadee UI", 10))
        self.chat_lbl.pack(side="right")
        self.view = tk.Label(left, bg="black")
        self.view.pack(pady=(6, 8))
        self.card_title = tk.Label(left, bg=BG, fg=FG, font=("Leelawadee UI", 20, "bold"))
        self.card_title.pack()
        self.hint = tk.Label(left, bg=BG, fg="#f0b232", font=("Leelawadee UI", 13))
        self.hint.pack(pady=(2, 8))
        row = tk.Frame(left, bg=BG)
        row.pack()
        tk.Button(row, text="◀ ใบก่อน", command=lambda: self.step(-1), bg=PANEL, fg=FG, relief="flat",
                  font=("Leelawadee UI", 11), padx=14, pady=8, activebackground="#404249").pack(side="left", padx=4)
        self.shoot = tk.Button(row, text="📸  ถ่าย + ส่ง  (Space)", command=self.capture, bg=ACC, fg="white",
                               relief="flat", font=("Leelawadee UI", 15, "bold"), padx=28, pady=10,
                               activebackground="#4752c4")
        self.shoot.pack(side="left", padx=8)
        tk.Button(row, text="ใบถัดไป ▶", command=lambda: self.step(1), bg=PANEL, fg=FG, relief="flat",
                  font=("Leelawadee UI", 11), padx=14, pady=8, activebackground="#404249").pack(side="left", padx=4)
        tk.Label(left, text="Space = ถ่าย · ← → = เปลี่ยนใบ · ภาพที่บันทึกเป็นภาพดิบจากกล้อง ไม่มีตัวหนังสือทับ",
                 bg=BG, fg=MUTED, font=("Leelawadee UI", 9)).pack(pady=(8, 0))

        # ---- right: checklist + log
        tk.Label(right, text="รายการการ์ด (★ = เน้น ถ่ายให้มาก · ตัวเลข = ภาพที่ถ่ายแล้ว)", bg=PANEL, fg=FG,
                 font=("Leelawadee UI", 11, "bold")).pack(anchor="w", padx=10, pady=(10, 4))
        grid = tk.Frame(right, bg=PANEL)
        grid.pack(padx=8, fill="x")
        self.btns = {}
        for i, c in enumerate(ORDER):
            b = tk.Button(grid, command=lambda c=c: self.select(c), relief="flat", anchor="w", justify="left",
                          font=("Leelawadee UI", 9), padx=6, pady=3, width=21)
            b.grid(row=i % 11, column=i // 11, padx=3, pady=2, sticky="w")
            self.btns[c] = b
        self.total = tk.Label(right, bg=PANEL, fg=FG, font=("Leelawadee UI", 11, "bold"))
        self.total.pack(anchor="w", padx=10, pady=(10, 2))
        tk.Label(right, text="ที่ส่งแล้ว", bg=PANEL, fg=MUTED, font=("Leelawadee UI", 9)).pack(anchor="w", padx=10)
        self.log = tk.Listbox(right, bg="#1e1f22", fg=FG, relief="flat", highlightthickness=0,
                              font=("Consolas", 9), activestyle="none")
        self.log.pack(fill="both", expand=True, padx=10, pady=(2, 10))

        root.bind("<space>", lambda e: self.capture())
        root.bind("<Left>", lambda e: self.step(-1))
        root.bind("<Right>", lambda e: self.step(1))
        root.protocol("WM_DELETE_WINDOW", self.close)

        if args.chat and not os.path.isdir(args.outbox):
            self.chat_ok = False
            self.chat_lbl.configure(text="✖ ไม่พบ outbox ของแชต: บันทึกในเครื่องอย่างเดียว", fg=NGC)
        elif args.chat:
            self.chat_ok = True
            self.chat_lbl.configure(text=f"✔ ส่งเข้า #captures ในชื่อ {args.name}", fg=OKC)
        else:
            self.chat_ok = False
            self.chat_lbl.configure(text="บันทึกในเครื่องอย่างเดียว (ไม่ส่งแชต)", fg=MUTED)

        self.refresh()
        threading.Thread(target=self.grab, daemon=True).start()
        self.tick()

    # ---- camera thread
    def grab(self):
        try:
            if self.args.fake:
                self.cam = FakeCam(self.args.fake)
            else:
                import siitec_io as sio
                self.cam = sio.open_camera(self.args.camera)
            self.q.put(("cam", f"● กล้อง: {getattr(self.cam, 'name', '?')}", OKC))
        except Exception as e:
            self.q.put(("cam", f"✖ เปิดกล้องไม่ได้: {e}", NGC))
            return
        while self.alive:
            try:
                self.frame = self.cam.read()
            except Exception as e:
                self.q.put(("cam", f"✖ กล้องไม่ส่งภาพ: {e} (เสียบสายใหม่)", NGC))
                time.sleep(1)

    def tick(self):
        while not self.q.empty():
            kind, text, color = self.q.get()
            self.cam_lbl.configure(text=text, fg=color)
        f = self.frame
        if f is not None:
            im = Image.fromarray(f)
            if im.width != 640:
                im = im.resize((640, round(im.height * 640 / im.width)))
            self._tk = ImageTk.PhotoImage(im)
            self.view.configure(image=self._tk)
        if self.alive:
            self.root.after(40, self.tick)

    # ---- cards
    def count(self, card):
        return len(glob.glob(os.path.join(self.folder, f"{card}_*.jpg")))

    def select(self, card):
        self.card = card
        self.refresh()

    def step(self, d):
        i = (ORDER.index(self.card) + d) % len(ORDER)
        self.select(ORDER[i])

    def refresh(self):
        total = 0
        for c, b in self.btns.items():
            n = self.count(c)
            total += n
            board, what = CARDS[c]
            star = "★" if c in FOCUS else "  "
            b.configure(text=f"{star}{c}  {board:<8} {n}",
                        bg=ACC if c == self.card else (DONE if n else "#383a40"),
                        fg="white" if (c == self.card or n) else FG)
        board, what = CARDS[self.card]
        n = self.count(self.card)
        col = OKC if what == "OK" else (NGC if what.startswith("NG") else MUTED)
        self.card_title.configure(text=f"การ์ด {self.card} · {board} · {what}", fg=col)
        self.hint.configure(text=f"ภาพที่ {n + 1}: {SHOTS[n % len(SHOTS)]}")
        self.total.configure(text=f"ถ่ายแล้วทั้งหมด {total} ภาพ")

    # ---- capture
    def capture(self):
        f = self.frame
        if f is None:
            return
        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        p = cap.next_name(self.folder, self.card)
        cv2.imwrite(p, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        msg = os.path.basename(p)
        if self.chat_ok:
            try:
                cap.post_to_outbox(p, self.card, self.args.name, self.args.outbox)
                msg += "  → #captures"
            except OSError as e:
                msg += f"  ✖ ส่งไม่ได้: {e.strerror}"
        self.log.insert(0, time.strftime("%H:%M:%S ") + msg)
        self.shoot.configure(bg=OKC)
        self.root.after(250, lambda: self.shoot.configure(bg=ACC))
        self.refresh()

    def close(self):
        self.alive = False
        try:
            if self.cam:
                self.cam.close()
        finally:
            self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--chat", action="store_true", help="post every picture to #captures")
    ap.add_argument("--name", default=os.environ.get("COMPUTERNAME", "friend"))
    ap.add_argument("--outbox", default=cap.OUTBOX)
    ap.add_argument("--fake", default=None, help="folder of pictures to use instead of a camera (test)")
    args = ap.parse_args()
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
