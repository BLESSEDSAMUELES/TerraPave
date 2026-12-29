# TerraPave model card

- Weights: `models/best.pt`
- Data: `datasets/rdd2022/data.yaml` (validation split)
- Caveat: this split also selected the best epoch, so scores are slightly optimistic. RDD2022's official test labels are not public.
- Image size: 640 | Device: Tesla T4 | Evaluated: 2026-12-28T22:47:02+00:00

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | ---: | ---: | ---: | ---: |
| longitudinal_crack | 0.642 | 0.669 | 0.689 | 0.390 |
| transverse_crack | 0.632 | 0.614 | 0.649 | 0.344 |
| alligator_crack | 0.697 | 0.663 | 0.716 | 0.398 |
| pothole | 0.616 | 0.452 | 0.528 | 0.240 |
| **all** | **0.647** | **0.600** | **0.645** | **0.343** |

Latency (ms/image): preprocess 0.86, inference 11.32, loss 0.0, postprocess 0.47
