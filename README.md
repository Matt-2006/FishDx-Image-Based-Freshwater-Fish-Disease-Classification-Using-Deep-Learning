# FishDx: Image-Based Freshwater Fish Disease Classification Using Deep Learning

COMP6826001 Deep Learning, final project, Group 10 (Bina Nusantara University).
Matthew Fitch Aurick (2802389922), Jayson Prasada Siswoyo (2802389260), Ivander Sanusi (2802414615).

FishDx classifies a photo of a freshwater carp into one of four classes:

| Code | Class |
| --- | --- |
| Healthy | No visible disease |
| BRD | Bacterial Red Disease |
| EUS | Epizootic Ulcerative Syndrome |
| BGD | Bacterial Gill Disease |

The final model is an ImageNet-pretrained EfficientNet-B0, served by a Streamlit app. **FishDx is a screening aid, not a diagnosis.** It was trained mainly on carp photographed in Bangladesh with one phone model, plus mixed-source images from India and the web, and it can be wrong with high confidence on other cameras, farms or species. Robustness to such data was not formally evaluated.

## Datasets

| Dataset | Used for | License |
| --- | --- | --- |
| [MatsyaDx-BD](https://data.mendeley.com/datasets/sxkynv9t7n/2) (Salam, 2026), Mendeley Data v2, DOI [10.17632/sxkynv9t7n.2](https://doi.org/10.17632/sxkynv9t7n.2) | Main source: 2,137 images of 86 fish (grass carp, rohu, silver carp), classes Healthy, BRD, EUS, BGD | CC BY 4.0 |
| [Freshwater Fish Disease: Aquaculture in South Asia](https://www.kaggle.com/datasets/subirbiswas19/freshwater-fish-disease-aquaculture-in-south-asia) (Biswas et al., 2024; Kaggle, uploader subirbiswas19) | Extra Healthy, BRD (folder "Bacterial Red") and BGD (folder "Bacterial gill") images: 748 after removing 302 exact duplicates (the page lists 250 images per class) | Not stated on the dataset page; part of the images come from websites, so do not redistribute |

The datasets are **not included** in this repository. Download them yourself and place them as described below. The Kaggle images were collected from a university agricultural department, a farm in Odisha (India) with expert help, and agricultural websites. Labels are used as given and were not verified. The other four Kaggle folders (Aeromoniasis, Fungal, Parasitic, Viral) are not used.

Merged dataset: 2,885 images (Healthy 1,127, BRD 901, BGD 525, EUS 332). Splits are 5-fold Stratified Group K-Fold, by fish for MatsyaDx-BD and by near-duplicate cluster (256-bit dHash, Hamming distance of at most 24, over flips and rotations) for Kaggle, so no individual appears in more than one split.

## Repository layout

```
fishdx/                      first experiment round (MatsyaDx-BD only), data/raw holds the downloaded datasets
fishdx_merged/               final experiment round on the merged dataset: checkpoints, results, data
fishdx_streamlit/            Streamlit app (app.py, model.py, style.css, requirements.txt)
FishDx_Experiment_Merged.ipynb   full pipeline: data build, experiments E1-E8, follow-ups, analysis, export
```

Adjust the names above if your folders differ.

## How to reproduce

1. Download MatsyaDx-BD and the Kaggle dataset. Put MatsyaDx-BD under `fishdx/data/raw/` and the Kaggle folder at `fishdx/data/Freshwater_Fish_Disease_Aquaculture_in_south_asia` (the `KAGGLE_MANUAL` setting in the notebook).
2. Open `FishDx_Experiment_Merged.ipynb` and run the cells in order. It builds the merged dataset and folds, trains every run on 5 folds, and writes results, figures and checkpoints to `fishdx_merged/`.
3. Training was done on a Windows 10 laptop with an NVIDIA RTX 5060 Laptop GPU, Python 3.10.11, PyTorch 2.11.0 (CUDA 12.8) and torchvision 0.26.0. The full chain takes a long time; a single EfficientNet-B0 fold takes about 4 to 6 minutes.

## Run the app

```bash
cd fishdx_streamlit
pip install -r requirements.txt
# put the exported checkpoint at model/best.pt, or point to it:
export FISHDX_CKPT=path/to/best.pt      # Windows PowerShell: $env:FISHDX_CKPT="path\to\best.pt"
streamlit run app.py
```

The app takes an uploaded or camera photo and shows the predicted class, the confidence, and the probability of all four classes. A slider (default 0.80) sets the confidence below which it warns that the result is uncertain. It runs on CPU.

## Results (merged dataset, 5-fold test, mean over folds)

| Model | Macro-F1 (all) | Macro-F1 (MatsyaDx-BD only) | Size | CPU latency |
| --- | --- | --- | --- | --- |
| Baseline CNN | 0.565 | 0.524 | 1.5 MB | 2.4 ms |
| ResNet-18, ImageNet-pretrained | 0.749 | 0.729 | 42.6 MB | 7.4 ms |
| EfficientNet-B0, ImageNet-pretrained | 0.794 | 0.779 | 15.3 MB | 10 ms |
| MobileNetV3-Small, ImageNet-pretrained | 0.791 | 0.776 | 5.8 MB | 4 ms |
| Final configuration (EfficientNet-B0, class-weighted CE), 3 seeds | about 0.79 | 0.776 (sd 0.022 over 3 seeds) | 15.3 MB | 10 ms |

Final configuration: EfficientNet-B0, ImageNet-pretrained, augmentation, Adam lr 1e-4, batch 32, at most 25 epochs with early stopping (patience 8), class-weighted cross-entropy.

Main limitations:

- Only 86 fish in the main dataset, so differences below the fold spread (about 0.04 to 0.10 macro-F1) are not reliable.
- EUS recall is low (about 0.38 on MatsyaDx-BD) and varies from 0.00 to 0.81 across folds; EUS is mostly confused with BRD.
- Kaggle scores are same-source and its labels are unverified, so they are not evidence of generalisation.
- Robustness to other cameras, farms, lighting and species was not formally evaluated.

See the final technical report for the full method, results and analysis.

## What to keep out of Git

Add to `.gitignore`:

```
fishdx/data/
fishdx_merged/data/
fishdx/checkpoints/
fishdx_merged/checkpoints/
*.zip
```

Keep the single exported app checkpoint (`fishdx_streamlit/model/best.pt`, about 16 MB) if you deploy from the repository.

## License and attribution

Code: add your chosen license here. MatsyaDx-BD is CC BY 4.0 (attribute the authors as above). The Kaggle dataset has no license stated on its page, so do not redistribute its images.
