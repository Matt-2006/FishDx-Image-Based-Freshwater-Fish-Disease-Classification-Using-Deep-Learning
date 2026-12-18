# FishDx: Freshwater Fish Disease Classification

COMP6826001 Deep Learning, Group 10: Matthew Fitch Aurick, Jayson Prasada Siswoyo, Ivander Sanusi.

## Problem
Classify a photo of a freshwater carp into Healthy, Bacterial Red Disease (BRD), Epizootic Ulcerative Syndrome (EUS) or Bacterial Gill Disease (BGD), as a quick screening aid for farmers.

## Data
2,885 images: MatsyaDx-BD (2,137 images, 86 fish, Bangladesh) plus 748 images from a Kaggle dataset (Biswas et al., 2024). Split into 5 folds by fish (or near-duplicate cluster for Kaggle), so no individual appears in two splits.

## Method
Baseline CNN, then eight one-factor experiments (augmentation, pretraining, architecture, learning rate, batch size, optimiser, epochs, class weighting), each evaluated on 5 folds. Final model: ImageNet-pretrained EfficientNet-B0, Adam lr 1e-4, batch 32, class-weighted cross-entropy.

## Results (test, mean of 5 folds)
| Model | Macro-F1 (all) | Macro-F1 (MatsyaDx-BD) |
| --- | --- | --- |
| Baseline CNN | 0.565 | 0.524 |
| ResNet-18 pretrained | 0.749 | 0.729 |
| EfficientNet-B0 pretrained | 0.794 | 0.779 |
| Final configuration (3 seeds) | about 0.79 | 0.776 |

Strong on BGD (recall 0.99) and Healthy (0.96); weak on EUS (about 0.38 recall), mostly confused with BRD. Robustness to other cameras, farms and species was not formally evaluated.

## App
Streamlit app: https://fishdx.streamlit.app/ (upload or camera photo, predicted class, confidence, probability per class, low-confidence warning, disclaimer).

## Limitations
Only 86 fish in the main dataset, one phone and region, unverified Kaggle labels, EUS unstable across folds. FishDx is a screening aid, not a diagnosis.
