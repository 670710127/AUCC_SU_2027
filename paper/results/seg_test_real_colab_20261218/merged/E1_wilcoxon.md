| run                          | model       | reference   |   n_images |   mean diff F1 |   wilcoxon p |
|:-----------------------------|:------------|:------------|-----------:|---------------:|-------------:|
| seg_test_real_local_20261217 | OpenCV      | Mask R-CNN  |         23 |     0.586231   |  2.69292e-05 |
| 20261218_1519_test_real      | YOLO11m-seg | GDINO+SAM2  |         23 |     0.00207157 |  0.492919    |