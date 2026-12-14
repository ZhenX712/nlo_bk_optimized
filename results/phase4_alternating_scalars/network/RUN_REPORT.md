# Experimental Phase4 Y0 ordering

Status: updates_finished
Accepted network updates: 3

Source: b14a280 phase4_y0_ordering/final.pt, iteration16. Forward-only C2 block; C2/sigma0 fixed during network backward.
Matched formal Filon plan for Y0 and all five evolved targets.
Sorting uses max+Top32 plus full-window mean square, margin=0.
Original initial hard guards and original loss cap 2.2999 unchanged.
Historical gradient acceptance remains unpassed; ordering is experimental.

Latest primary loss: 11.6061074566
Latest original loss: 2.26594866506

| Pair | Loss | Violations | Width(log k) | Min raw gap |
|---|---:|---:|---:|---:|
| 0_2 | 8.31304 | 640 | 0.736252 | -0.00494334 |
| 2_4 | 0.0691638 | 1030 | 1.18583 | -9.04815e-05 |
| 0_4 | 0.728088 | 721 | 0.830082 | -0.000525314 |
| 0_6 | 0 | 0 | 0 | 8.11147e-06 |
| 0_8 | 0 | 0 | 0 | 3.73268e-05 |
| 0_10 | 0 | 0 | 0 | 0.000132146 |

Final 500000 validation is pending unless final_500000/objectives.json exists.
Do not interpret a running/pending job as completed validation.
