CAMERA-mode IR sensor check (my_filter, ir branch, camera part). See report.md: card 03 (the black IR LED is missing,
only the clear LED is left) is ALWAYS judged OK on camera photos (ir -> OK x46), and card 20 (trimpot missing)
sometimes. OWLv2 wordings for the black LED were weak. Ideas: find the clear LED first (it is on every IR card) and
look right next to it, side by side, for a second LED-sized dark round blob (the black LED sits beside the clear one,
same size); use brightness only (dark in every channel), so it works under coloured lamps; or new wordings
("two LEDs side by side", "a black LED next to a clear LED", "an IR transmitter and receiver pair", "a black infrared
receiver LED" are already in words.json). Keep the trimpot check working. Do not touch the practice-pictures branch.
