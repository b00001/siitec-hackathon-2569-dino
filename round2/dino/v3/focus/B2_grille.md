CAMERA-mode grille check (ultrasonic front). A previous try replaced the OWLv2 grille2/cap check with an OpenCV
texture test inside the two round transducers: it fixed many lamp scenes (cards 06 10 18 much better) but made REAL
webcam photos worse (06: 3.56 -> 2.44, 07: 3.20 -> 2.20), because real webcam frames are softer than the synthetic
ones. Keep the current OWLv2 check as the main rule and use a texture / brightness comparison ONLY when OWLv2 is
unsure (scores near the thresholds), and make any texture measure scale-aware (relative to the transducer size and to
the other transducer on the same board, never an absolute level). Real-photo scores must not drop.
The earlier attempt's code is in C:\Users\zcban\SIITecHA_diNOO\round2\dino\v3\try\v3_B_grille\script.py (read it).
