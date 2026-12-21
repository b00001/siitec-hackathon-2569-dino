"""Cut the 20 printed cards out of organizer/pictures/print_A4.pdf along the dashed lines -> cards/NN.png (300 dpi).
Each cell = the paper a team cuts out: white margin + picture + "NN OK/NG" label, 1134 x 950 px = 9.6 x 8.0 cm.
Dashed cut lines (300 dpi, same on every page): x 94-1228 | 1251-2385, y 303-1253 | 1277-2228 | 2252-3202."""
import os
import fitz, numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
pdf = os.path.join(HERE, "..", "..", "organizer", "pictures", "print_A4.pdf")
out = os.path.join(HERE, "cards"); os.makedirs(out, exist_ok=True)
COLS = [(94, 1228), (1251, 2385)]
ROWS = [(303, 1253), (1277, 2228), (2252, 3202)]

n = 0
for page in fitz.open(pdf):
    pix = page.get_pixmap(dpi=300)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
    for y0, y1 in ROWS:
        for x0, x1 in COLS:
            card = img[y0:y1 + 1, x0:x1 + 1]
            if n == 20 or card[50:-50, 50:-50].mean() > 250:      # past the last card / empty cell
                continue
            n += 1
            cv2.imwrite(os.path.join(out, f"{n:02d}.png"), cv2.cvtColor(card, cv2.COLOR_RGB2BGR))
print(n, "cards ->", out)
