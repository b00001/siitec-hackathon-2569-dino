A vision expert (Gemini Hydrogen) looked at pictures of this version's wrong decisions. Its findings:

1. **`us_front` OK → `NG grille` (37 errors, [us_front_OK__got_us_front_grille.jpg](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/visual/us_front_OK__got_us_front_grille.jpg))**
   - **Seen:** In 9/10 tiles, the green `grille` box sits on the **4-pin header** (parallel metal pins match `"a speaker grille"`), and twice (`synth 16_s07618`, `synth 05_s00884`) `grille MISSING` sits on the **silver crystal**. Pairing the header or crystal against a real round transducer makes the mesh look smooth and bright (`texR 0.07–0.10`, `brR > 1.8`).
   - **Fix:** In `_is_ring_box` and `_find_ring_pair` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/script.py#L462-L506)), tighten ring aspect ratio from `0.50–2.0` to `0.72–1.38`, raise `CAM_RING_MIN_AREA` from `0.0015` to `0.015`, anchor pairs on `P["silver"]` first, and set `[grille]` in [prompts.txt](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/prompts.txt#L1-L2) to `"a round speaker grille - four pins - crystal"`.

2. **`ir pot_ir` → `OK` (32 errors, [ir_pot_ir__got_ir_OK.jpg](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/visual/ir_pot_ir__got_ir_OK.jpg))**
   - **Seen:** On `03 NG` (black LED missing), green `irled` boxes land **off the PCB on the dark green mat** or near the 3-pin header (6/10 tiles), or fail completely with `irled 0.00` (2/10 tiles). On `20 NG` (`synth 20_s08773`), `pot` sits over the **empty trimpot hole** whose bright silkscreen border passes `max()`.
   - **Fix:** In `_ir_photo_geom` and `check_ir_camera` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/script.py#L198-L410)), extract the **inner PCB contour** (not the outer green mat) for LED coordinates, return `ir_ok = False` at lines 368/394 when localization fails, and replace `sm_g[...].max()` at line 322 with the **central 40% median** against `CAM_POT_BRIGHT`.

3. **`us_front grille` → `OK` (27 errors, [us_front_grille__got_us_front_OK.jpg](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/visual/us_front_grille__got_us_front_OK.jpg))**
   - **Seen:** Three tiles grab the **4-pin header** as the second `grille`. In the other 7/10, colored or uneven light keeps `cap` at `0.00–0.11` while `[grille]` scores `0.12–0.21` on the flat cap, and **spotlights/glare on the real mesh grille** equalize cross-board brightness (`brR 1.01–1.30 < 1.40`) while cap/print texture keeps `texR 0.48–0.93 >= 0.45`.
   - **Fix:** Remove `"white"` from `[cap]` in [prompts.txt](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/prompts.txt#L4-L5) (`"a flat smooth plastic disc"`), and in `_ring_stats` + `check_grille_camera` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/script.py#L430-L593)), compare each circle's **own outer rim (`0.65–0.90r`) minus inner core (`<= 0.45r`)** dark-hole contrast instead of cross-board `brR`/`q30R`.

4. **`charger OK` → `us_back NG ic` (26 errors, [charger_OK__got_us_back_ic.jpg](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/visual/charger_OK__got_us_back_ic.jpg))**
   - **Seen:** All 10 tiles place one `ic` box on the 8-pin chip and a second `ic` box (`0.21–0.34`) squarely on the **silver micro-USB port**, triggering `CAM_CHIP2` (`0.20`).
   - **Fix:** In `board_type` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/script.py#L171-L187)), check `top(D, "socket") >= 0.20` before `us_back` (matching `PICTURES` mode), filter out `P["chip"]` boxes overlapping `P["usb"]`/`"socket"` (`iou >= 0.2`) in `parts_in_card`, and add `"- silver USB connector"` to `[chip]` in [prompts.txt](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/prompts.txt#L7-L8).

5. **`ir OK` → `NG pot_ir` (20 errors, [ir_OK__got_ir_pot_ir.jpg](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/visual/ir_OK__got_ir_pot_ir.jpg))**
   - **Seen:** In 8/10 tiles, `irled MISSING` sits **outside the PCB on the green mat or white paper margin** because `cled` missed and `outer` locked onto a header or border highlight; in `real 08_a` and `synth 13_s04030`, shadow or glare washes out the `"blue"` cue (`pot 0.00`).
   - **Fix:** Set `[pot]` in [prompts.txt](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/prompts.txt#L10-L11) to `"a square trimmer potentiometer with a cross slot"` (falling back to part-sized `P["potw"]` boxes), and confine `led_xy` + `tgt_mask` in `check_ir_camera` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/script.py#L329-L403)) strictly inside the **PCB contour** away from the header end.

6. **`us_back ic` → `charger NG usb` (13 errors, [us_back_ic__got_charger_usb.jpg](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/visual/us_back_ic__got_charger_usb.jpg))**
   - **Seen:** Dim frames, shadows, and colored spotlights hide one of the 2 ICs (`chip2 < 0.20`), so `board_type` falls through to `else: return "charger"` and fails `CAM_USB_OK` (`0.08`)—the same catch-all behind 11 `ir_pot_ir → charger OK` errors.
   - **Fix:** Replace the blind `else: return "charger"` in `board_type` ([script.py](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/script.py#L180-L187)): classify `us_back` vs `charger` by **PCB aspect ratio** inside the mat (`>= 1.35` elongated vs `< 1.35` square) plus `socket`/`usb` or lowered `CAM_CHIP2` (`0.12`), and change `[chip]` in [prompts.txt](file:///C:/Users/zcban/SIITecHA_diNOO/round2/dino/v3/base_r2/prompts.txt#L7-L8) to `"a rectangular integrated circuit chip with side pins - four pins"`.


Implement the fixes you agree with (most points first). Before NEW_WORDS / SUMMARY, write a section
'REPORT:' with one line per Hydrogen finding: done / partly / not done, and why.

IMPORTANT for this try: the GPU machines are offline, so use ONLY wordings that are already in words.json (as labels
or as "- negative" lines; e.g. "four pins", "a white connector header", "an 8-pin chip", "a 14-pin chip",
"a USB socket", "a round silver sensor" are there). NEW_WORDS must be [].
