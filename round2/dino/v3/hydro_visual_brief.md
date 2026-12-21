Do NOT edit anything. You are a vision expert helping a hackathon team (SIITec round 2: a webcam looks down at a
printed card of one circuit board; the script must say OK / NG and which part is missing; judges use prank coloured
lamps and uneven light; only OWLv2 + Python/NumPy/OpenCV allowed, no training, no other model).
Board types: ultrasonic FRONT (2 metal mesh grilles; NG = one replaced by a flat white plastic cap), ultrasonic BACK
(3 IC chips + a 4-pin header; NG = one IC missing), IR sensor (blue trimpot, black IR LED next to a clear LED;
NG = trimpot or black LED missing), CHARGER (square board, micro USB port; NG = port missing).

LOOK AT THE PICTURES (open every image file):
{VISUAL}\*.jpg  - sheets of the version's WRONG decisions; each tile: left = camera picture, right = what the script
                  drew (green boxes = parts it found, grey = other OWLv2 boxes, header = board type: verdict); the
                  bottom line gives set / picture name / the right answer / the values the script used.
{VISUAL}\index.md - which sheet is which mistake and how many pictures.
Also read: {BASE}\script.py, {BASE}\prompts.txt, {BASE}\report.md.

For the 6 biggest mistake groups, say what you SEE in the pictures that explains the mistake (e.g. "the speaker-grille
box sits on the 4-pin header", "the black LED is in shadow", "glare covers the USB port", "the card is cut off"), and
one concrete, colour-independent fix for each (geometry, relative position of parts, size relative to the board,
texture, local contrast, other OWLv2 wordings or negative wordings like "- four pins"). Be specific about which
function / setting in script.py to change. Max 600 words, numbered findings. End with a line "END OF REPORT".
