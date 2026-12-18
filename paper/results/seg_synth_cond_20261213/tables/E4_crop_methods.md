|                                                |   coverage |   background leakage |   corner err px |
|:-----------------------------------------------|-----------:|---------------------:|----------------:|
| ('YOLO11m-seg', 'warpPerspective (4 corners)') |      0.963 |                0.012 |           2.297 |
| ('YOLO11m-seg', 'bbox crop')                   |      0.998 |                0.136 |          11.098 |
| ('YOLO11m-seg', 'warpAffine (minAreaRect)')    |      0.996 |                0.086 |           5.842 |
| ('Mask R-CNN', 'warpPerspective (4 corners)')  |      0.963 |                0.007 |           1.606 |
| ('Mask R-CNN', 'bbox crop')                    |      0.998 |                0.144 |          11.418 |
| ('Mask R-CNN', 'warpAffine (minAreaRect)')     |      0.998 |                0.071 |           4.472 |
| ('GDINO+SAM2', 'warpPerspective (4 corners)')  |      0.940 |                0.003 |           1.929 |
| ('GDINO+SAM2', 'bbox crop')                    |      0.999 |                0.176 |          12.912 |
| ('GDINO+SAM2', 'warpAffine (minAreaRect)')     |      0.997 |                0.056 |           3.788 |
| ('OpenCV', 'warpPerspective (4 corners)')      |      0.948 |                0.033 |           4.730 |
| ('OpenCV', 'bbox crop')                        |      0.996 |                0.169 |          14.463 |
| ('OpenCV', 'warpAffine (minAreaRect)')         |      0.995 |                0.090 |           7.311 |