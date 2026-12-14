# Experimental Phase4 Y0 ordering

Status: updates_finished
Accepted network updates: 2

Source: 3410c56 iteration19 continuation; bounded C2 search, fixed scalar NN VJP.
Matched formal Filon plan for Y0 and all five evolved targets.
Sorting uses max+Top32 plus full-window mean square, margin=0.
Original initial hard guards and original loss cap 2.2999 unchanged.
Historical gradient acceptance remains unpassed; ordering is experimental.

Latest primary loss: 9.24286913758
Latest original loss: 2.27096422229

| Pair | Loss | Violations | Width(log k) | Min raw gap |
|---|---:|---:|---:|---:|
| 0_2 | 7.8326 | 624 | 0.717831 | -0.00480688 |
| 2_4 | 0.0500152 | 888 | 1.02235 | -6.28842e-05 |
| 0_4 | 0.521787 | 633 | 0.728768 | -0.000445466 |
| 0_6 | 0 | 0 | 0 | 9.00897e-06 |
| 0_8 | 0 | 0 | 0 | 3.84504e-05 |
| 0_10 | 0 | 0 | 0 | 0.000132582 |

Final 500000 validation is pending unless final_500000/objectives.json exists.
Do not interpret a running/pending job as completed validation.
