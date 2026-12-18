# her2_rf: oracle labels at equal size

Mean per set (n = labelled molecules):

| set | n | heavy | GenScore | CNN aff. | Uni-Dock | consensus | SA | QED |
|---|---|---|---|---|---|---|---|---|
| forest GNRPA 100 playouts | 884 | 20.7 | 25.0 | 5.80 | -9.24 | 0.168 | 2.09 | 0.67 |
| forest GNRPA 900 playouts | 423 | 23.5 | 29.5 | 6.30 | -10.22 | 0.249 | 2.02 | 0.62 |
| prior playouts | 300 | 20.6 | 22.5 | 5.32 | -7.67 | 0.094 | 2.87 | 0.60 |
| known ligands >= 7 | 150 | 36.2 | 50.4 | 7.58 | -9.75 | 0.469 | 3.14 | 0.36 |
| docking run B top 400 | 400 | 30.8 | 49.9 | 7.63 | -11.33 | 0.561 | 2.48 | 0.40 |

Difference to the prior playouts of the same size (heavy-atom bins), weighted by the set's own bin counts:

| set | GenScore | CNN aff. | Uni-Dock | consensus |
|---|---|---|---|---|
| forest GNRPA 100 playouts | +1.61 | +0.37 | -1.19 | +0.057 |
| forest GNRPA 900 playouts | +2.81 | +0.41 | -1.77 | +0.091 |
| known ligands >= 7 | +19.05 | +0.93 | -2.48 | +0.314 |
| docking run B top 400 | +19.14 | +1.12 | -3.32 | +0.370 |
