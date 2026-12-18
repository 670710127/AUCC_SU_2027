|                                                |   coverage |   background leakage |   corner err px |
|:-----------------------------------------------|-----------:|---------------------:|----------------:|
| ('YOLO11m-seg', 'warpPerspective (4 corners)') |      0.974 |                0.036 |           3.319 |
| ('YOLO11m-seg', 'bbox crop')                   |      0.999 |                0.172 |           9.855 |
| ('YOLO11m-seg', 'warpAffine (minAreaRect)')    |      0.998 |                0.148 |           8.310 |
| ('GDINO+SAM2', 'warpPerspective (4 corners)')  |      0.958 |                0.019 |           2.097 |
| ('GDINO+SAM2', 'bbox crop')                    |      1.000 |                0.219 |          11.543 |
| ('GDINO+SAM2', 'warpAffine (minAreaRect)')     |      0.999 |                0.152 |           8.138 |