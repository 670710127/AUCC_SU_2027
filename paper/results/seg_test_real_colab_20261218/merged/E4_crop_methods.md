| run                          | model       | crop method                 |   coverage |   background leakage |   corner err px |
|:-----------------------------|:------------|:----------------------------|-----------:|---------------------:|----------------:|
| seg_test_real_local_20261217 | Mask R-CNN  | warpPerspective (4 corners) |   0.97847  |            0.0331993 |         2.59493 |
| seg_test_real_local_20261217 | Mask R-CNN  | bbox crop                   |   0.999169 |            0.201446  |        10.9941  |
| seg_test_real_local_20261217 | Mask R-CNN  | warpAffine (minAreaRect)    |   0.999316 |            0.159893  |         8.41184 |
| seg_test_real_local_20261217 | OpenCV      | warpPerspective (4 corners) |   0.891988 |            0.103349  |        10.7908  |
| seg_test_real_local_20261217 | OpenCV      | bbox crop                   |   0.972065 |            0.258204  |        19.307   |
| seg_test_real_local_20261217 | OpenCV      | warpAffine (minAreaRect)    |   0.968505 |            0.234018  |        17.8526  |
| 20261218_1519_test_real      | YOLO11m-seg | warpPerspective (4 corners) |   0.973638 |            0.0356843 |         3.31911 |
| 20261218_1519_test_real      | YOLO11m-seg | bbox crop                   |   0.9992   |            0.171921  |         9.8549  |
| 20261218_1519_test_real      | YOLO11m-seg | warpAffine (minAreaRect)    |   0.998113 |            0.148151  |         8.30958 |
| 20261218_1519_test_real      | GDINO+SAM2  | warpPerspective (4 corners) |   0.957957 |            0.0189206 |         2.09699 |
| 20261218_1519_test_real      | GDINO+SAM2  | bbox crop                   |   0.999593 |            0.218658  |        11.5429  |
| 20261218_1519_test_real      | GDINO+SAM2  | warpAffine (minAreaRect)    |   0.998864 |            0.152059  |         8.1376  |