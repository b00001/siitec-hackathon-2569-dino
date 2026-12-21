# Loop report: base_r1

- practice: mean 4.00/4 per card, pictures fully right 20/20
- real: mean 3.09/4 per card, pictures fully right 157/206
- synth: mean 3.02/4 per card, pictures fully right 455/616
- uneven: mean 2.77/4 per card, pictures fully right 194/300

MAIN SCORE (0.5 real + 0.5 lamp) = 3.055
MAIN_U (real + lamp + uneven light) / 3 = 2.961

| card | want | practice | real | lamp | uneven | most common wrong decisions (board type -> verdict) |
|---|---|---|---|---|---|---|
| 01 | us_back ic | 4.00 | 3.27 | 3.25 | 2.55 | charger->usb x13, us_back->OK x8, ir->OK x3 |
| 02 | us_back OK | 4.00 | 3.10 | 2.62 | 3.20 | us_front->grille x8, us_back->ic x7, charger->usb x5 |
| 03 | ir pot_ir | 4.00 | 2.29 | 1.78 | 1.60 | ir->OK x30, us_front->grille x5, charger->OK x5 |
| 04 | charger OK | 4.00 | 3.06 | 1.83 | 2.74 | us_back->ic x15, charger->usb x6, ir->pot_ir x2 |
| 05 | us_front OK | 4.00 | 3.56 | 3.12 | 2.33 | us_front->grille x13, ir->pot_ir x1 |
| 06 | us_front grille | 4.00 | 3.56 | 2.63 | 1.78 | us_front->OK x24 |
| 07 | us_front grille | 4.00 | 3.20 | 2.48 | 2.46 | us_front->OK x20 |
| 08 | ir OK | 4.00 | 3.00 | 3.10 | 2.77 | ir->pot_ir x14, us_front->grille x2 |
| 09 | charger usb | 4.00 | 2.76 | 3.68 | 3.40 | ir->OK x5, us_back->OK x3, ir->pot_ir x2 |
| 10 | us_front grille | 4.00 | - | 2.67 | 2.17 | us_front->OK x23 |
| 11 | charger OK | 4.00 | - | 2.31 | 2.57 | us_back->ic x11, charger->usb x5 |
| 12 | us_front grille | 4.00 | - | 3.33 | 4.00 | ir->pot_ir x6, charger->OK x2, us_back->ic x1 |
| 13 | ir OK | 4.00 | - | 3.47 | 2.46 | ir->pot_ir x6, us_front->grille x2, charger->usb x1 |
| 14 | us_front OK | 4.00 | - | 3.61 | 3.08 | us_front->grille x6 |
| 15 | charger usb | 4.00 | - | 3.58 | 3.69 | charger->OK x3, us_back->ic x1, ir->pot_ir x1 |
| 16 | us_front OK | 4.00 | - | 3.43 | 3.00 | us_front->grille x9 |
| 17 | charger usb | 4.00 | - | 3.64 | 2.67 | charger->OK x4, ir->OK x1, us_front->grille x1 |
| 18 | us_front grille | 4.00 | - | 3.22 | 2.57 | us_front->OK x9, charger->usb x1 |
| 19 | charger usb | 4.00 | - | 3.59 | 3.53 | charger->OK x3, us_back->ic x2, ir->pot_ir x2 |
| 20 | ir pot_ir | 4.00 | - | 3.12 | 2.88 | charger->OK x6, us_front->grille x3, ir->OK x2 |

Wrong examples (set name: board type -> verdict | why):
- real 01_aa (want us_back ic): us_back -> OK | chip3 0.19
- real 01_ad (want us_back ic): ir -> OK | pot 0.06 irled 0.59
- real 01_ag (want us_back ic): us_back -> OK | chip3 0.19
- real 02_g (want us_back OK): us_front -> grille | grille2 0.00 cap 0.00
- real 02_h (want us_back OK): us_front -> grille | grille2 0.00 cap 0.00
- real 02_i (want us_back OK): us_front -> grille | grille2 0.00 cap 0.00
- real 03_b (want ir pot_ir): ir -> OK | pot 0.17 irled 0.58
- real 03_h (want ir pot_ir): ir -> OK | pot 0.25 irled 0.00
- real 03_j (want ir pot_ir): ir -> OK | pot 0.13 irled 0.50
- real 04_d (want charger OK): us_back -> ic | chip3 0.14
- real 04_f (want charger OK): us_back -> ic | chip3 0.16
- real 04_h (want charger OK): ir -> pot_ir | pot 0.10 irled 0.71
- real 05_q (want us_front OK): us_front -> grille | grille2 0.20 cap 0.13
- real 05_r (want us_front OK): us_front -> grille | grille2 0.12 cap 0.17
- real 06_g (want us_front grille): us_front -> OK | grille2 0.18 cap 0.11
- real 06_q (want us_front grille): us_front -> OK | grille2 0.14 cap 0.09
- real 07_a (want us_front grille): us_front -> OK | grille2 0.20 cap 0.12
- real 07_b (want us_front grille): us_front -> OK | grille2 0.20 cap 0.11
- real 07_n (want us_front grille): us_front -> OK | grille2 0.15 cap 0.07
- real 08_a (want ir OK): ir -> pot_ir | pot 0.00 irled 0.26
- real 08_j (want ir OK): us_front -> grille | grille2 0.00 cap 0.00
- real 08_l (want ir OK): ir -> pot_ir | pot 0.00 irled 0.48
- real 09_e (want charger usb): ir -> OK | pot 0.18 irled 0.51
- real 09_f (want charger usb): us_back -> OK | IC blobs 5
- real 09_h (want charger usb): ir -> pot_ir | pot 0.14 irled 0.85
- synth 01_s01222 (want us_back ic): charger -> usb | usb 0.00
- synth 01_s01729 (want us_back ic): charger -> usb | usb 0.00
- synth 01_s01976 (want us_back ic): us_back -> OK | chip3 0.19
- synth 02_s00026 (want us_back OK): us_back -> ic | IC blobs 2
- synth 02_s00351 (want us_back OK): us_back -> ic | IC blobs 1
- synth 02_s00650 (want us_back OK): charger -> usb | usb 0.00
- synth 03_s00182 (want ir pot_ir): ir -> OK | pot 0.07 irled 0.45
- synth 03_s00390 (want ir pot_ir): ir -> OK | pot 0.10 irled 0.51
- synth 03_s00429 (want ir pot_ir): ir -> OK | pot 0.06 irled 0.50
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
- synth 08_s01313 (want ir OK): ir -> pot_ir | pot 0.17 irled 0.86
- synth 08_s01508 (want ir OK): ir -> pot_ir | pot 0.00 irled 0.70
- synth 08_s01872 (want ir OK): ir -> pot_ir | pot 0.07 irled 0.89
- synth 09_s01339 (want charger usb): charger -> OK | usb 0.09
- synth 09_s05213 (want charger usb): us_front -> grille | grille2 0.00 cap 0.13
- synth 09_s06500 (want charger usb): ir -> OK | pot 0.10 irled 0.19
- synth 10_s01144 (want us_front grille): us_front -> OK | grille2 0.23 cap 0.00
- synth 10_s01352 (want us_front grille): us_front -> OK | grille2 0.16 cap 0.00
- synth 10_s02535 (want us_front grille): us_front -> OK | grille2 0.14 cap 0.00
- synth 11_s01534 (want charger OK): us_back -> ic | chip3 0.09
- synth 11_s02080 (want charger OK): us_back -> ic | chip3 0.17
- synth 11_s02301 (want charger OK): us_back -> ic | chip3 0.14
- synth 12_s01014 (want us_front grille): charger -> OK | usb 0.12
- synth 12_s01066 (want us_front grille): ir -> pot_ir | pot 0.00 irled 1.74
- synth 12_s01859 (want us_front grille): ir -> pot_ir | pot 0.00 irled 1.11
- synth 13_s04030 (want ir OK): ir -> pot_ir | pot 0.00 irled 0.07
- synth 13_s05096 (want ir OK): ir -> pot_ir | pot 0.13 irled 0.72
- synth 13_s07514 (want ir OK): ir -> pot_ir | pot 0.09 irled 0.94
- synth 14_s01391 (want us_front OK): us_front -> grille | grille2 0.12 cap 0.00
- synth 14_s01989 (want us_front OK): us_front -> grille | grille2 0.09 cap 0.00
- synth 14_s07644 (want us_front OK): us_front -> grille | grille2 0.16 cap 0.16
- synth 15_s00715 (want charger usb): us_back -> ic | chip3 0.13
- synth 15_s01846 (want charger usb): ir -> pot_ir | pot 0.00 irled 0.59
- synth 15_s03783 (want charger usb): charger -> OK | usb 0.09
- synth 16_s01573 (want us_front OK): us_front -> grille | grille2 0.08 cap 0.00
- synth 16_s01638 (want us_front OK): us_front -> grille | grille2 0.30 cap 0.15
- synth 16_s01924 (want us_front OK): us_front -> grille | grille2 0.23 cap 0.27
- synth 17_s02041 (want charger usb): ir -> OK | pot 0.10 irled 0.55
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
- synth 20_s03432 (want ir pot_ir): ir -> OK | pot 0.10 irled 0.09
- uneven 01_s00016 (want us_back ic): charger -> usb | usb 0.06
- uneven 01_s00037 (want us_back ic): charger -> OK | usb 0.11
- uneven 01_s00049 (want us_back ic): charger -> usb | usb 0.06
- uneven 02_s00119 (want us_back OK): charger -> usb | usb 0.00
- uneven 02_s00187 (want us_back OK): us_back -> ic | chip3 0.14
- uneven 02_s00273 (want us_back OK): us_back -> ic | chip3 0.13
- uneven 03_s00029 (want ir pot_ir): ir -> OK | pot 0.12 irled 0.58
- uneven 03_s00082 (want ir pot_ir): ir -> OK | pot 0.08 irled 0.48
- uneven 03_s00089 (want ir pot_ir): ir -> OK | pot 0.07 irled 0.49
- uneven 04_s00073 (want charger OK): charger -> usb | usb 0.07
- uneven 04_s00135 (want charger OK): us_back -> ic | chip3 0.15
- uneven 04_s00238 (want charger OK): charger -> usb | usb 0.06
- uneven 05_s00006 (want us_front OK): us_front -> grille | grille2 0.08 cap 0.00
- uneven 05_s00086 (want us_front OK): us_front -> grille | grille2 0.08 cap 0.14
- uneven 05_s00138 (want us_front OK): us_front -> grille | grille2 0.19 cap 0.38
- uneven 06_s00004 (want us_front grille): us_front -> OK | grille2 0.16 cap 0.06
- uneven 06_s00067 (want us_front grille): us_front -> OK | grille2 0.19 cap 0.06
- uneven 06_s00074 (want us_front grille): us_front -> OK | grille2 0.19 cap 0.00
- uneven 07_s00085 (want us_front grille): us_front -> OK | grille2 0.16 cap 0.00
- uneven 07_s00150 (want us_front grille): us_front -> OK | grille2 0.21 cap 0.00
- uneven 07_s00223 (want us_front grille): us_front -> OK | grille2 0.18 cap 0.00
- uneven 08_s00048 (want ir OK): ir -> pot_ir | pot 0.20 irled 0.84
- uneven 08_s00162 (want ir OK): ir -> pot_ir | pot 0.00 irled 0.09
- uneven 08_s00172 (want ir OK): ir -> pot_ir | pot 0.12 irled 0.85
- uneven 09_s00244 (want charger usb): ir -> pot_ir | pot 0.10 irled 0.82
- uneven 09_s00286 (want charger usb): us_back -> OK | chip3 0.18
- uneven 10_s00000 (want us_front grille): us_front -> OK | grille2 0.14 cap 0.00
- uneven 10_s00002 (want us_front grille): us_front -> OK | grille2 0.17 cap 0.00
- uneven 10_s00022 (want us_front grille): us_front -> OK | grille2 0.14 cap 0.00
- uneven 11_s00031 (want charger OK): us_back -> ic | chip3 0.15
- uneven 11_s00061 (want charger OK): charger -> usb | usb 0.07
- uneven 11_s00141 (want charger OK): us_back -> ic | chip3 0.12
- uneven 13_s00028 (want ir OK): ir -> pot_ir | pot 0.07 irled 0.90
- uneven 13_s00042 (want ir OK): charger -> usb | usb 0.07
- uneven 13_s00050 (want ir OK): ir -> pot_ir | pot 0.09 irled 0.94
- uneven 14_s00065 (want us_front OK): us_front -> grille | grille2 0.08 cap 0.00
- uneven 14_s00126 (want us_front OK): us_front -> grille | grille2 0.08 cap 0.00
- uneven 14_s00179 (want us_front OK): us_front -> grille | grille2 0.15 cap 0.14
- uneven 15_s00012 (want charger usb): charger -> OK | usb 0.08
- uneven 16_s00040 (want us_front OK): us_front -> grille | grille2 0.25 cap 0.17
- uneven 16_s00093 (want us_front OK): us_front -> grille | grille2 0.07 cap 0.00
- uneven 16_s00211 (want us_front OK): us_front -> grille | grille2 0.12 cap 0.00
- uneven 17_s00128 (want charger usb): charger -> OK | usb 0.10
- uneven 17_s00221 (want charger usb): us_back -> OK | IC blobs 7
- uneven 17_s00234 (want charger usb): charger -> OK | usb 0.08
- uneven 18_s00001 (want us_front grille): us_front -> OK | grille2 0.18 cap 0.08
- uneven 18_s00032 (want us_front grille): us_front -> OK | grille2 0.14 cap 0.07
- uneven 18_s00147 (want us_front grille): us_front -> OK | grille2 0.14 cap 0.09
- uneven 19_s00167 (want charger usb): charger -> OK | usb 0.10
- uneven 19_s00232 (want charger usb): charger -> OK | usb 0.11
- uneven 20_s00010 (want ir pot_ir): us_front -> grille | grille2 0.00 cap 0.00
- uneven 20_s00013 (want ir pot_ir): charger -> OK | usb 0.22
- uneven 20_s00026 (want ir pot_ir): charger -> OK | usb 0.17

PRACTICE 20/20: yes
