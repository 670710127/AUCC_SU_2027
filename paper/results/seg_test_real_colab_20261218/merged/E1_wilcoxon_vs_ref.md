| reference   | model       |   n_images |   mean F1 ref |   mean F1 model |   mean diff F1 |   wilcoxon p |
|:------------|:------------|-----------:|--------------:|----------------:|---------------:|-------------:|
| Mask R-CNN  | GDINO+SAM2  |         23 |        0.9773 |          0.9968 |        -0.0196 |       0.0056 |
| Mask R-CNN  | OpenCV      |         23 |        0.9773 |          0.3910 |         0.5862 |       0.0000 |
| Mask R-CNN  | YOLO11m-seg |         23 |        0.9773 |          0.9947 |        -0.0175 |       0.0126 |