"""Synthetic contest scenes: a printed card (cards/NN.png, cut from print_A4.pdf) lying on the white table under the
webcam stand, lit by room light plus a coloured lamp (red / green / blue, or none), seen by a cheap webcam at 640 x 480.
Matches the real captures in dino/captures (card photo ~380-440 px long, light-grey glossy table with glare, low
saturation, small camera tilt, any card rotation).

    python synth.py --count 3000 --index 0 --of 2 --out scenes        # worker 0 of 2 makes scenes 0, 2, 4, ...
Each scene k is fully determined by (--seed, k): any one can be made again anywhere with --only k.
Writes scenes/NN_sKKKKK.jpg and scenes/meta.jsonl (card, light colour, strength, ...).
"""
import argparse, json, math, os
from multiprocessing import Pool
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 640, 480
CARD_DPI_PX_PER_CM = 300 / 2.54          # cards/NN.png are 300 dpi
LIGHTS = {"none": (0, 0, 0), "red": (1.0, 0.08, 0.05), "green": (0.10, 1.0, 0.15), "blue": (0.08, 0.20, 1.0)}
LIGHT_P = {"none": 0.16, "red": 0.28, "green": 0.28, "blue": 0.28}


def load_cards(folder):
    cards = {}
    for f in sorted(os.listdir(folder)):
        if f.endswith((".png", ".jpg")):
            im = cv2.cvtColor(cv2.imread(os.path.join(folder, f)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            im = im ** 2.2                                  # to linear light
            # ink on paper: a little less saturated and darker than the PDF, paper white ~0.9
            grey = im.mean(2, keepdims=True)
            im = grey + (im - grey) * 0.85
            cards[f[:2]] = np.clip(im * 0.9, 0, 1)
    return cards


def smooth_noise(rng, h, w, scale, amp):
    small = rng.normal(0, 1, (max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def table(rng):
    """Glossy white table: grey-white base, slow shading, 0-3 soft glare patches from ceiling lights."""
    base = rng.uniform(0.38, 0.62)                                   # linear; ~V 165-205 after the camera
    t = np.full((H, W), base, np.float32)
    gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    t *= 1 + rng.uniform(-0.18, 0.18) * gx + rng.uniform(-0.18, 0.18) * gy
    t += smooth_noise(rng, H, W, 40, 0.015)
    for _ in range(rng.integers(0, 4)):                               # elongated glare (fluorescent tubes)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        a, b = rng.uniform(60, 260), rng.uniform(15, 70)
        ang = rng.uniform(0, math.pi)
        x, y = gx * W / 2 + W / 2 - cx, gy * H / 2 + H / 2 - cy
        u, v = x * math.cos(ang) + y * math.sin(ang), -x * math.sin(ang) + y * math.cos(ang)
        t += rng.uniform(0.10, 0.45) * np.exp(-((u / a) ** 2 + (v / b) ** 2) * 2)
    tint = 1 + rng.normal(0, 0.015, 3).astype(np.float32)
    return np.clip(t, 0, 2)[..., None] * tint


def place_card(rng, card, out_meta):
    """Homography from the card image to the frame: scale, any rotation, shift, small camera tilt."""
    px_per_cm = rng.uniform(38, 56)                                  # real captures: 42-55
    s = px_per_cm / CARD_DPI_PX_PER_CM
    ch, cw = card.shape[:2]
    small = cv2.resize(card, (max(8, int(cw * s * 1.5)), max(8, int(ch * s * 1.5))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    k = 1 / 1.5
    ang = rng.uniform(0, 2 * math.pi)
    cx = W / 2 + rng.normal(0, 45); cy = H / 2 + rng.normal(0, 35)
    corners = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    c0 = (corners - [sw / 2, sh / 2]) * k
    R = np.float32([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    dst = c0 @ R.T + [cx, cy]
    # camera tilt: one side of the card looks a bit shorter (aspect 1.15-1.4 in real shots)
    tilt = rng.uniform(0, 0.16); tdir = rng.uniform(0, 2 * math.pi)
    d = np.float32([math.cos(tdir), math.sin(tdir)])
    proj = (dst - [cx, cy]) @ d
    dst = dst - np.outer(proj * tilt * (proj > 0), d) + rng.normal(0, 2.0, dst.shape)
    M = cv2.getPerspectiveTransform(corners, dst.astype(np.float32))
    rgb = cv2.warpPerspective(small, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.ones((sh, sw), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    out_meta.update(px_per_cm=round(px_per_cm, 1), angle=round(math.degrees(ang) % 360, 1), tilt=round(tilt, 3),
                    center=[round(cx), round(cy)])
    return rgb, mask


def lighting(rng, meta):
    """Room light (white, slow falloff) + coloured lamp: a soft spot from a full-frame wash to a tight pool."""
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    amb = rng.uniform(0.75, 1.25)
    room = amb * (1 + smooth_noise(rng, H, W, 120, 0.06))
    L = np.repeat(room[..., None], 3, 2) * (1 + rng.normal(0, 0.03, 3).astype(np.float32))   # slightly warm/cool
    name = rng.choice(list(LIGHT_P), p=list(LIGHT_P.values()))
    meta.update(light=str(name), ambient=round(float(amb), 2))
    if name == "none":
        meta.update(strength=0.0)
        return L
    col = np.float32(LIGHTS[name])
    # contest lamps are bright: mostly strong (the colour swamps the room light), sometimes a moderate tint
    strength = float(rng.uniform(3.0, 15.0) if rng.random() < 0.75 else rng.uniform(0.5, 3.0))
    sx, sy = rng.normal(W / 2, 0.25 * W), rng.normal(H / 2, 0.25 * H)  # aimed at the card, roughly
    # a spotlight: mostly a pool about the card's size, sometimes a whole-frame wash
    sig = (rng.uniform(0.12, 0.45) if rng.random() < 0.65 else rng.uniform(0.45, 1.2)) * W
    d2 = ((gx - sx) ** 2 + (gy - sy) ** 2) / sig ** 2
    if rng.random() < 0.5:
        spot = np.exp(-d2 / 2)                                        # soft lamp
        shape = "soft"
    else:                                                             # projector / reflector: disc with a soft rim
        rim = rng.uniform(0.08, 0.35)
        spot = np.clip((1.0 - np.sqrt(d2)) / rim + 0.5, 0, 1).astype(np.float32)
        spot = spot * spot * (3 - 2 * spot)
        shape = "disc"
    L += strength * spot[..., None] * col
    if strength > 3 and rng.random() < 0.6:                           # the lamp swamps the room: room light counts less
        L = L - np.repeat(room[..., None], 3, 2) * rng.uniform(0.3, 0.75)
    meta.update(strength=round(strength, 2), spot=[round(float(sx)), round(float(sy))], sigma=round(float(sig)),
                shape=shape)
    return L


def camera(rng, lin, meta):
    """Cheap webcam: auto exposure, partial auto white balance, blur, vignetting, noise, gamma, JPEG.
    Under a bright lamp the camera usually exposes for the brightest patch: that colour clips, the rest goes dark."""
    strong = meta.get("strength", 0) > 2.0
    if strong and rng.random() < 0.85:
        m = float(np.percentile(lin.max(2), rng.uniform(95, 99.8)))
        lin = lin * (rng.uniform(0.85, 1.3) / max(m, 1e-3))           # >1: the lamp's colour clips
        meta["metering"] = "bright"
    else:
        m = float(np.percentile(lin.mean(2), 60))
        lin = lin * (rng.uniform(0.36, 0.58) / max(m, 1e-3))          # AE: table ~V 160-200 as in real shots
        meta["metering"] = "average"
    awb = rng.uniform(0.0, 0.35 if strong else 0.7)                   # webcams correct colour casts only partly
    g = lin.reshape(-1, 3).mean(0); g = g.mean() / np.maximum(g, 1e-3)
    lin = lin * (1 + awb * (g - 1))
    gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    lin *= (1 - rng.uniform(0, 0.25) * (gx ** 2 + gy ** 2) / 2)[..., None]
    img = np.clip(lin, 0, 1) ** (1 / 2.2)
    blk = rng.uniform(0.01, 0.08)                                     # cheap sensor: crushed blacks
    img = np.clip((img - blk) / (1 - blk), 0, 1)
    # webcam: a bit soft, sometimes shaky
    s = rng.uniform(0.6, 1.6)
    img = cv2.GaussianBlur(img, (0, 0), s)
    if rng.random() < 0.15:
        k = int(rng.integers(3, 9)); ker = np.zeros((k, k), np.float32); ker[k // 2] = 1 / k
        R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        img = cv2.filter2D(img, -1, cv2.warpAffine(ker, R, (k, k)))
    sd = rng.uniform(0.006, 0.03)                                     # noise, worst in the dark parts
    img += rng.normal(0, 1, img.shape).astype(np.float32) * sd * (1.6 - img)
    ycc = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)       # colour bleeds (chroma is low-res)
    ycc[..., 1:] = cv2.GaussianBlur(ycc[..., 1:], (0, 0), rng.uniform(0.8, 2.0))
    img = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    q = int(rng.integers(55, 92))
    meta.update(awb=round(awb, 2), blur=round(s, 2), jpeg=q)
    return img, q


UNEVEN = False   # --uneven: light that is not the same everywhere on the card (what the team saw on site)


def uneven(rng, lin, mask, meta):
    """Strong light fall-off across the card, a soft shadow band across it, and glare spots on the glossy print."""
    gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    a = rng.uniform(0, 2 * math.pi)
    ramp = gx * math.cos(a) + gy * math.sin(a)                       # -1 .. 1 along a random direction
    lo = rng.uniform(0.25, 0.6)                                       # darkest side gets this share of the light
    lin = lin * (lo + (1 - lo) * (ramp + 1) / 2)[..., None]
    if rng.random() < 0.6:                                            # shadow band (stand, arm, phone) across the card
        b = rng.uniform(0, math.pi); off = rng.uniform(-0.5, 0.5); wid = rng.uniform(0.08, 0.3)
        d = gx * math.cos(b) + gy * math.sin(b) - off
        band = np.exp(-(d / wid) ** 2 * 2)
        lin = lin * (1 - rng.uniform(0.3, 0.7) * band)[..., None]
    for _ in range(int(rng.integers(1, 4))):                          # glare on the glossy printed card
        cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        sx, sy = rng.uniform(0.03, 0.15), rng.uniform(0.01, 0.06)
        t = rng.uniform(0, math.pi)
        u = (gx - (cx * 2 - 1)) * math.cos(t) + (gy - (cy * 2 - 1)) * math.sin(t)
        v = -(gx - (cx * 2 - 1)) * math.sin(t) + (gy - (cy * 2 - 1)) * math.cos(t)
        g = np.exp(-((u / sx) ** 2 + (v / sy) ** 2))
        lin = lin + (rng.uniform(0.3, 1.2) * g * mask)[..., None] * lin.reshape(-1, 3).max(0) / 3
    meta.update(uneven=True, falloff=round(lo, 2))
    return lin


def scene(k, seed, cards, rng_cards=None):
    rng = np.random.default_rng([seed, k])
    ids = sorted(cards)
    card = ids[int(rng.integers(len(ids)))]
    meta = {"k": k, "card": card}
    back = table(rng)
    rgb, mask = place_card(rng, cards[card], meta)
    # the paper casts a faint shadow and is a hair brighter than the table
    shadow = cv2.GaussianBlur(mask, (0, 0), 6)
    shadow = np.roll(np.roll(shadow, int(rng.integers(-4, 5)), 0), int(rng.integers(-4, 5)), 1)
    back = back * (1 - 0.12 * shadow[..., None] * (1 - mask[..., None]))
    albedo = back * (1 - mask[..., None]) + rgb * mask[..., None]
    if rng.random() < 0.3:                                            # shadow of the stand / an arm
        gx, gy = np.meshgrid(np.arange(W), np.arange(H))
        a = rng.uniform(0, math.pi); off = rng.uniform(-200, 200)
        dist = (gx - W / 2) * math.cos(a) + (gy - H / 2) * math.sin(a) - off
        sh = 1 / (1 + np.exp(-dist / rng.uniform(8, 40)))
        albedo = albedo * (1 - rng.uniform(0.15, 0.45) * sh[..., None])
        meta["shadow"] = True
    lin = albedo * lighting(rng, meta)
    if UNEVEN:
        lin = uneven(rng, lin, mask, meta)
    img, q = camera(rng, lin, meta)
    return img, q, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2569)
    ap.add_argument("--out", default="scenes")
    ap.add_argument("--cards", default=os.path.join(HERE, "cards"))
    ap.add_argument("--only", type=int, nargs="*", help="make just these scene numbers")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--uneven", action="store_true", help="uneven light on the card (fall-off, shadow band, glare)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ks = list(a.only) if a.only else list(range(a.index, a.count, a.of))
    with Pool(a.procs, initializer=_init, initargs=(a.cards, a.seed, a.uneven)) as pool, \
            open(os.path.join(a.out, "meta.jsonl"), "a", encoding="utf-8") as mf:
        for n, (name, data, meta) in enumerate(pool.imap_unordered(_make, ks, chunksize=8), 1):
            with open(os.path.join(a.out, name + ".jpg"), "wb") as f:
                f.write(data)
            mf.write(json.dumps(dict(meta, name=name)) + "\n")
            if n % 250 == 0 or n == len(ks):
                print(f"{n}/{len(ks)} scenes", flush=True)
    print("done", a.out, flush=True)


_CARDS, _SEED = None, None


def _init(folder, seed, uneven_light=False):
    global _CARDS, _SEED, UNEVEN
    UNEVEN = uneven_light
    cv2.setNumThreads(1)
    _CARDS, _SEED = load_cards(folder), seed


def _make(k):
    img, q, meta = scene(k, _SEED, _CARDS)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return f"{meta['card']}_s{k:05d}", buf.tobytes(), meta


if __name__ == "__main__":
    main()
