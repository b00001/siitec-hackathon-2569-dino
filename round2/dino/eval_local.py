"""Replay saved OWLv2 detections through script.py the way the app calls it; compare with the expected lights."""
import json, os, sys, types
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
PICS = os.path.join(HERE, "..", "organizer", "pictures")
dets_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "dets_v1_friend1.json")
script_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "script.py")
R = json.load(open(dets_path))
EXPECT = {"OK": ["02", "04", "05", "08", "11", "13", "14", "16"], "grille": ["06", "07", "10", "12", "18"],
          "ic": ["01"], "pot_ir": ["03", "20"], "usb": ["09", "15", "17", "19"]}
want = {n: k for k, ns in EXPECT.items() for n in ns}
COL = {"OK": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "pot_ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}
src = open(script_path, encoding="utf-8").read()
ok_red = ok_rgb = 0
for name in sorted(R):
    mod = types.ModuleType("script")                    # fresh script each picture (no vote carry-over)
    exec(compile(src, "script.py", "exec"), mod.__dict__)
    img = cv2.cvtColor(cv2.imread(os.path.join(PICS, f"{name}.jpg")), cv2.COLOR_BGR2RGB)
    found = mod.my_filter(img, [dict(d, box=list(d["box"])) for d in R[name]])
    cmds = mod.my_control(found, {})
    exp = want[name[:2]]
    red_ok = ("LED R 0" in cmds) == (exp == "OK")
    rgb_ok = COL[exp] in cmds
    ok_red += red_ok
    ok_rgb += rgb_ok
    print(f"{name}: {mod.STATE['kind']:9s} {mod.STATE['why']:28s} -> {cmds}  expect {exp:7s} {'PASS' if red_ok and rgb_ok else 'FAIL'}")
print(f"red light correct {ok_red}/20 · RGB correct {ok_rgb}/20 · score {2*ok_red + 2*ok_rgb}/80 (if scored like the 40-point test x2)")
