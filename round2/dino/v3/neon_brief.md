You are improving ONE version of a hackathon defect checker. Another process measures it; you only edit code.

## The task (SIITec Hackathon 2569, round 2 final)
A webcam looks down at a printed card (a photo of one circuit board on white paper). The team's script.py decides
OK / NG and sets two lights on an Arduino. There are 4 board types and 20 cards:
- ultrasonic front (cards 05 06 07 10 12 14 16 18): 2 metal grilles; NG = a grille missing (white plastic cap instead) -> red
- ultrasonic back (01 02): 3 IC chips; NG = an IC missing -> blue
- IR sensor (03 08 13 20): blue trimpot + black IR LED + clear LED; NG = trimpot or black IR LED missing -> yellow
- charger (04 09 11 15 17 19): micro USB port; NG = the port missing -> magenta
Light code (PDF page 27): OK = "LED R 0" + "RGB 0 255 0"; NG = "LED R 1" + RGB of the missing part:
grille 255 0 0 / IC 0 0 255 / trimpot or IR LED 255 255 0 / micro USB 255 0 255. Every card has at most one missing part.
The judges test with the webcam under prank lighting (strong red/green/blue lamps). The app's 20 practice pictures
(the original photos, no paper) must ALWAYS be 100 % right.

## Where
- Your folder: {FOLDER}. Edit ONLY {FOLDER}\script.py and {FOLDER}\prompts.txt (edit_file / write_file).
  Do not touch any other file. Do not run commands.
- Read for context (read only):
  - {FOLDER}\report.md: the latest measurement of this base version (per card: practice / real photos / lamp scenes,
    and wrong examples with the board type and the values the script printed in "why").
  - C:\Users\zcban\SIITecHA_diNOO\round2\organizer\siitec_app.py (how the app calls the four functions; parse_prompts;
    the Brain class) and siitec_io.py (Owl.find: each [label] is scored on its own, best wording per spot, NMS 0.3,
    20 boxes per label, then the 50 best boxes overall reach my_filter).
  - C:\Users\zcban\SIITecHA_diNOO\round2\dino\v3\words.json: OWLv2 wordings already measured on every loop picture
    (free to use). New wordings are allowed but cost a GPU run: list them on the NEW_WORDS line.
  - C:\Users\zcban\SIITecHA_diNOO\round2\dino\v2\runs\sweep1_auc.json: how well each wording separated
    "part there" from "part missing" (AUC; practice / real / synth columns).

## Hard rules (never break)
1. Decisions come only from the picture pixels and the OWLv2 detections. Never read or OCR the printed card number or
   the printed "OK"/"NG" text, no per-card special cases, no file names, no memorised pictures.
2. Only OWLv2 + Python, NumPy, OpenCV. No training, no other model, no internet.
3. my_preprocess must return the picture unchanged (same size, same pixels): the measurement replays cached OWLv2
   boxes of the full frame. It may still compute things into STATE.
4. my_control must follow the light code above and send both lights; my_draw must not crash.
5. Keep both modes (camera / practice pictures) working; the 20 practice pictures must stay 20/20.

## Code style
- Settings are top-level UPPERCASE names in the settings block with a short comment; thresholds there, not inline.
- Keep my_filter readable; small helper functions are fine. No prints except the existing one in my_control.
- Keep it as simple as the fix allows. Prefer measurements that do not depend on lamp colour (brightness, texture,
  geometry, relative OWLv2 scores) over absolute colour.

## Focus for this try
{FOCUS}

## When done, end your answer with exactly these lines (nothing after them)
NEW_WORDS: <json list of new OWLv2 wordings you put in prompts.txt that are not in words.json, or []>
SUMMARY: <one sentence: what you changed and why>
