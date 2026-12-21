CAMERA-mode board type, ONLY the charger-vs-ultrasonic-back confusion: chargers 04 and 11 under lamps are taken for
the back (us_back -> ic) because the 2nd chip box is high on chargers too. Make the smallest change that separates
these two: e.g. the back has 3 big 14/16-pin ICs in a row on a long board, the charger 1 small 8-pin IC on a square
board with a micro USB / big pads; use chip box count / size / aspect / spacing relative to the card box, the
"a USB socket" / "a silver metal USB connector" boxes, or whole-board wordings already in words.json. A previous
broader rewrite of board_type (try v3_A_type) lost points on lamp scenes: do not rewrite the other rules.
