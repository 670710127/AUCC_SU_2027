| model        |   preprocess_ms |   inference_ms |   postprocess_ms |   crop_quality_ms |   column_assignment_ms |
|:-------------|----------------:|---------------:|-----------------:|------------------:|-----------------------:|
| YOLO11m-seg  |          36.935 |         35.343 |            8.397 |            48.889 |                849.667 |
| Mask R-CNN   |           1.780 |        134.174 |           25.230 |            25.431 |                595.169 |
| GDINO+SAM2   |          32.860 |        856.436 |            0.068 |            21.654 |                591.173 |
| Gemini (seg) |         nan     |        nan     |          nan     |           nan     |                nan     |
| OpenCV       |           0.000 |          9.520 |            1.411 |            26.382 |                603.697 |