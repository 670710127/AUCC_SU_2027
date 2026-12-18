|                                               |   coverage |   background leakage |   corner err px |
|:----------------------------------------------|-----------:|---------------------:|----------------:|
| ('Mask R-CNN', 'warpPerspective (4 corners)') |      0.978 |                0.033 |           2.595 |
| ('Mask R-CNN', 'bbox crop')                   |      0.999 |                0.201 |          10.994 |
| ('Mask R-CNN', 'warpAffine (minAreaRect)')    |      0.999 |                0.160 |           8.412 |
| ('OpenCV', 'warpPerspective (4 corners)')     |      0.892 |                0.103 |          10.791 |
| ('OpenCV', 'bbox crop')                       |      0.972 |                0.258 |          19.307 |
| ('OpenCV', 'warpAffine (minAreaRect)')        |      0.969 |                0.234 |          17.853 |