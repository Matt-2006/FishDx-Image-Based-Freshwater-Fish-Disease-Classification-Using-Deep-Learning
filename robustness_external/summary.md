# External robustness check

- Model: `C:\Users\auric\Saved_Data\BINUS\Semester 5\Deep Learning\Final Project\fishdx_streamlit\model\best.pt` (resnet18); images evaluated: 2450 (skipped unreadable: 0); low-confidence threshold: 0.60
- Source labels are the uploader's, not verified by an expert: values are **agreement with the source label**, not accuracy.

## A. Folders with an equivalent class in our model

| Source folder | Expected | n | Agreement (95% CI) | Mean conf. | Low-conf. % | Agreement if conf. >= thr. (coverage) |
|---|---|---|---|---|---|---|
| Bacterial Red disease | BRD | 350 | 0.15 (0.11–0.19) | 0.82 | 18% | 0.10 (82%) |
| Bacterial gill disease | BGD | 350 | 0.26 (0.22–0.31) | 0.87 | 11% | 0.26 (89%) |
| Healthy Fish | Healthy | 350 | 0.85 (0.81–0.88) | 0.90 | 8% | 0.88 (92%) |

Predicted class per folder (counts):

| Source folder | Healthy | BRD | EUS | BGD |
|---|---|---|---|---|
| Bacterial Red disease | 212 | 51 | 40 | 47 |
| Bacterial gill disease | 240 | 18 | 1 | 91 |
| Healthy Fish | 297 | 24 | 11 | 18 |

Mean confidence when the prediction agrees with the source label: 0.89; when it disagrees: 0.85 (low-confidence warning fires on 14% of the disagreements).

## B. Folders WITHOUT an equivalent class (behaviour only)

| Source folder | n | Predicted class distribution | Mean conf. | Low-conf. % |
|---|---|---|---|---|
| Bacterial diseases - Aeromoniasis | 350 | Healthy 88%, BRD 2%, EUS 6%, BGD 4% | 0.92 | 7% |
| Fungal diseases Saprolegniasis | 350 | Healthy 52%, BRD 13%, EUS 7%, BGD 29% | 0.80 | 19% |
| Parasitic diseases | 350 | Healthy 76%, BRD 7%, EUS 9%, BGD 8% | 0.88 | 11% |
| Viral diseases White tail disease | 350 | Healthy 52%, BRD 28%, EUS 4%, BGD 16% | 0.81 | 19% |

## C. Overlap with our training data

Compared with 2137 training images: exact copies 0, near-duplicates incl. exact copies (dHash distance <= 4) 0. No overlap found, so the set can be called external with respect to the files.
