Mode routing and card finding. Some webcam frames are routed into PICTURES mode (no paper found + sharp), where the
OpenCV dark-blob IC count runs and is wrong for webcam frames (report.md: "IC blobs" in why on real / lamp pictures).
Make the PICTURES mode stricter so it only triggers for the app's clean practice pictures (they are exactly the
organizer photos: board on a grey / green / black studio background filling the frame, very sharp, low noise), and
make find_card more robust under spotlights (a bright coloured pool with dark surroundings) e.g. edge / quadrilateral
based instead of one global Otsu threshold. The 20 practice pictures must stay in PICTURES mode and 20/20.
