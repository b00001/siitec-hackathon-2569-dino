CAMERA-mode grille check (ultrasonic front, function my_filter, us_front branch, camera thresholds CAM_GRILLE2_OK /
CAM_CAP_NG). See report.md: NG cards 06 07 10 (one grille replaced by a flat white plastic cap) are often judged OK,
and OK cards 05 16 sometimes judged NG. The 2nd "a speaker grille" box also fires on the white cap. Find a better
two-grilles-vs-one test for camera photos: other / extra wordings ("a round silver sensor", "a silver mesh circle",
"a round metal grille with holes", "a white plastic ring with metal mesh", "an empty white ring", ...), comparing the
two round boxes with each other (the cap box vs the grille box: score of mesh wordings vs cap wordings on the SAME
spot), or OpenCV texture inside each round box (a metal mesh has fine high-frequency texture, a plastic cap is flat
and bright; use brightness / texture, not colour; must hold under red / green / blue lamps). Do not touch the
practice-pictures branch.
