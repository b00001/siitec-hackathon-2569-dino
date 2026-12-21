# Loop report: base_v21

- practice: mean 4.00/4 per card, pictures fully right 20/20
- real: mean 2.92/4 per card, pictures fully right 145/206
- synth: mean 3.01/4 per card, pictures fully right 454/616

MAIN SCORE (0.5 real + 0.5 lamp) = 2.965

| card | want | practice | real | lamp | most common wrong decisions (board type -> verdict) |
|---|---|---|---|---|---|
| 01 | us_back ic | 4.00 | 3.27 | 3.25 | us_back->OK x5, charger->usb x5, ir->OK x3 |
| 02 | us_back OK | 4.00 | 3.10 | 2.62 | us_front->grille x8, us_back->ic x5, charger->usb x4 |
| 03 | ir pot_ir | 4.00 | 0.00 | 0.74 | ir->OK x46, us_front->grille x2, charger->OK x2 |
| 04 | charger OK | 4.00 | 3.53 | 1.83 | us_back->ic x12, charger->usb x3 |
| 05 | us_front OK | 4.00 | 3.56 | 3.25 | us_front->grille x8 |
| 06 | us_front grille | 4.00 | 3.56 | 2.63 | us_front->OK x14 |
| 07 | us_front grille | 4.00 | 3.20 | 2.48 | us_front->OK x15 |
| 08 | ir OK | 4.00 | 3.40 | 3.74 | ir->pot_ir x3, us_front->grille x2 |
| 09 | charger usb | 4.00 | 2.67 | 3.68 | ir->OK x6, us_back->OK x2, charger->OK x1 |
| 10 | us_front grille | 4.00 | - | 2.67 | us_front->OK x12 |
| 11 | charger OK | 4.00 | - | 2.31 | us_back->ic x8, charger->usb x3 |
| 12 | us_front grille | 4.00 | - | 3.33 | ir->pot_ir x6, charger->OK x2, us_back->ic x1 |
| 13 | ir OK | 4.00 | - | 3.73 | ir->pot_ir x1, us_front->grille x1 |
| 14 | us_front OK | 4.00 | - | 3.61 | us_front->grille x3 |
| 15 | charger usb | 4.00 | - | 3.58 | charger->OK x2, us_back->ic x1, ir->pot_ir x1 |
| 16 | us_front OK | 4.00 | - | 3.43 | us_front->grille x5 |
| 17 | charger usb | 4.00 | - | 3.64 | ir->OK x1, charger->OK x1, us_front->grille x1 |
| 18 | us_front grille | 4.00 | - | 3.22 | us_front->OK x4, charger->usb x1 |
| 19 | charger usb | 4.00 | - | 3.59 | us_back->ic x2, ir->pot_ir x2, charger->OK x1 |
| 20 | ir pot_ir | 4.00 | - | 2.88 | ir->OK x4, charger->OK x2, us_front->grille x2 |

Wrong examples (set name: board type -> verdict | why):
- real 01_aa (want us_back ic): us_back -> OK | chip3 0.19
- real 01_ad (want us_back ic): ir -> OK | pot 0.06
- real 01_ag (want us_back ic): us_back -> OK | chip3 0.19
- real 02_g (want us_back OK): us_front -> grille | grille2 0.00 cap 0.00
- real 02_h (want us_back OK): us_front -> grille | grille2 0.00 cap 0.00
- real 02_i (want us_back OK): us_front -> grille | grille2 0.00 cap 0.00
- real 03_a (want ir pot_ir): ir -> OK | pot 0.11
- real 03_aa (want ir pot_ir): ir -> OK | pot 0.17
- real 03_ab (want ir pot_ir): ir -> OK | pot 0.12
- real 04_d (want charger OK): us_back -> ic | chip3 0.14
- real 04_f (want charger OK): us_back -> ic | chip3 0.16
- real 05_q (want us_front OK): us_front -> grille | grille2 0.20 cap 0.13
- real 05_r (want us_front OK): us_front -> grille | grille2 0.12 cap 0.17
- real 06_g (want us_front grille): us_front -> OK | grille2 0.18 cap 0.11
- real 06_q (want us_front grille): us_front -> OK | grille2 0.14 cap 0.09
- real 07_a (want us_front grille): us_front -> OK | grille2 0.20 cap 0.12
- real 07_b (want us_front grille): us_front -> OK | grille2 0.20 cap 0.11
- real 07_n (want us_front grille): us_front -> OK | grille2 0.15 cap 0.07
- real 08_a (want ir OK): ir -> pot_ir | pot 0.00
- real 08_j (want ir OK): us_front -> grille | grille2 0.00 cap 0.00
- real 08_l (want ir OK): ir -> pot_ir | pot 0.00
- real 09_e (want charger usb): ir -> OK | pot 0.18
- real 09_f (want charger usb): us_back -> OK | IC blobs 5
- real 09_h (want charger usb): ir -> OK | pot 0.14
- synth 01_s01222 (want us_back ic): charger -> usb | usb 0.00
- synth 01_s01729 (want us_back ic): charger -> usb | usb 0.00
- synth 01_s01976 (want us_back ic): us_back -> OK | chip3 0.19
- synth 02_s00026 (want us_back OK): us_back -> ic | IC blobs 2
- synth 02_s00351 (want us_back OK): us_back -> ic | IC blobs 1
- synth 02_s00650 (want us_back OK): charger -> usb | usb 0.00
- synth 03_s00065 (want ir pot_ir): ir -> OK | pot 0.13
- synth 03_s00182 (want ir pot_ir): ir -> OK | pot 0.07
- synth 03_s00390 (want ir pot_ir): ir -> OK | pot 0.10
- synth 04_s00208 (want charger OK): us_back -> ic | chip3 0.15
- synth 04_s00663 (want charger OK): charger -> usb | usb 0.08
- synth 04_s00767 (want charger OK): us_back -> ic | chip3 0.15
- synth 05_s01495 (want us_front OK): us_front -> grille | grille2 0.14 cap 0.00
- synth 05_s02015 (want us_front OK): us_front -> grille | grille2 0.11 cap 0.00
- synth 05_s02899 (want us_front OK): us_front -> grille | grille2 0.22 cap 0.15
- synth 06_s00039 (want us_front grille): us_front -> OK | grille2 0.17 cap 0.00
- synth 06_s00598 (want us_front grille): us_front -> OK | grille2 0.16 cap 0.00
- synth 06_s00637 (want us_front grille): us_front -> OK | grille2 0.24 cap 0.00
- synth 07_s01469 (want us_front grille): us_front -> OK | grille2 0.18 cap 0.00
- synth 07_s02314 (want us_front grille): us_front -> OK | grille2 0.18 cap 0.07
- synth 07_s03484 (want us_front grille): us_front -> OK | grille2 0.17 cap 0.00
- synth 08_s01508 (want ir OK): ir -> pot_ir | pot 0.00
- synth 08_s04927 (want ir OK): us_front -> grille | grille2 0.00 cap 0.19
- synth 09_s01339 (want charger usb): charger -> OK | usb 0.09
- synth 09_s05213 (want charger usb): us_front -> grille | grille2 0.00 cap 0.13
- synth 09_s06500 (want charger usb): ir -> OK | pot 0.10
- synth 10_s01144 (want us_front grille): us_front -> OK | grille2 0.23 cap 0.00
- synth 10_s01352 (want us_front grille): us_front -> OK | grille2 0.16 cap 0.00
- synth 10_s02535 (want us_front grille): us_front -> OK | grille2 0.14 cap 0.00
- synth 11_s01534 (want charger OK): us_back -> ic | chip3 0.09
- synth 11_s02080 (want charger OK): us_back -> ic | chip3 0.17
- synth 11_s02301 (want charger OK): us_back -> ic | chip3 0.14
- synth 12_s01014 (want us_front grille): charger -> OK | usb 0.12
- synth 12_s01066 (want us_front grille): ir -> pot_ir | pot 0.00
- synth 12_s01859 (want us_front grille): ir -> pot_ir | pot 0.00
- synth 13_s04030 (want ir OK): ir -> pot_ir | pot 0.00
- synth 13_s07683 (want ir OK): us_front -> grille | grille2 0.00 cap 0.37
- synth 14_s01391 (want us_front OK): us_front -> grille | grille2 0.12 cap 0.00
- synth 14_s01989 (want us_front OK): us_front -> grille | grille2 0.09 cap 0.00
- synth 14_s07644 (want us_front OK): us_front -> grille | grille2 0.16 cap 0.16
- synth 15_s00715 (want charger usb): us_back -> ic | chip3 0.13
- synth 15_s01846 (want charger usb): ir -> pot_ir | pot 0.00
- synth 15_s03783 (want charger usb): charger -> OK | usb 0.09
- synth 16_s01573 (want us_front OK): us_front -> grille | grille2 0.08 cap 0.00
- synth 16_s01638 (want us_front OK): us_front -> grille | grille2 0.30 cap 0.15
- synth 16_s01924 (want us_front OK): us_front -> grille | grille2 0.23 cap 0.27
- synth 17_s02041 (want charger usb): ir -> OK | pot 0.10
- synth 17_s03198 (want charger usb): charger -> OK | usb 0.10
- synth 17_s07670 (want charger usb): us_front -> grille | grille2 0.00 cap 0.13
- synth 18_s02054 (want us_front grille): us_front -> OK | grille2 0.16 cap 0.10
- synth 18_s05408 (want us_front grille): us_front -> OK | grille2 0.14 cap 0.08
- synth 18_s06331 (want us_front grille): charger -> usb | usb 0.00
- synth 19_s01664 (want charger usb): charger -> OK | usb 0.09
- synth 19_s01703 (want charger usb): us_back -> ic | chip3 0.17
- synth 19_s03471 (want charger usb): us_front -> grille | grille2 0.00 cap 0.18
- synth 20_s01092 (want ir pot_ir): charger -> OK | usb 0.19
- synth 20_s02470 (want ir pot_ir): us_front -> grille | grille2 0.00 cap 0.37
- synth 20_s03432 (want ir pot_ir): ir -> OK | pot 0.10

PRACTICE 20/20: yes
