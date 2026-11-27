# FishDx - Streamlit app

Struktur folder:

```
fishdx_streamlit/
├── app.py            # aplikasi Streamlit (UI + inferensi)
├── style.css         # tema dark-navy FishDx
├── .streamlit/config.toml  # tema + batas upload 20 MB
├── model.py          # definisi arsitektur
├── requirements.txt
└── model/
    └── best.pt       # <- TARUH MODEL TERBAIK DI SINI
```

## Langkah
1. Jalankan sel terakhir notebook (`export_best_model()`), lalu salin
   `checkpoints/e8_classweighted/fold0/best.pt` ke folder `model/` (nama file tetap `best.pt`).
2. Install dependency: `pip install -r requirements.txt`
3. Jalankan: `streamlit run app.py`

## Catatan
- Preprocessing meniru evaluasi di FishDx_Experiment.ipynb: sisi terpendek maks 384 px, squash 256x256, lalu 224x224, normalisasi ImageNet.
- Urutan kelas: Healthy, BRD, EUS, BGD (sama dengan `CLASS_NAMES` di notebook).
- Checkpoint harus berformat `{"arch", "state_dict", "classes", "cfg"}`.
- Screening aid saja, bukan diagnosis.
