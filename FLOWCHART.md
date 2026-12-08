# Alur Proyek

![Flowchart proyek](flowchart.png)

Gambar di atas adalah **flowchart** (notasi standar: START → proses → keputusan → END),
dibuat oleh `scripts/make_flowchart.py`. Jalankan ulang kalau alur berubah:

```bash
python scripts/make_flowchart.py
```

Bagian 1–3 di bawah adalah **diagram alur data** (pipeline), bukan flowchart — dipakai
untuk melihat transformasi file dari data mentah sampai keluaran. Keduanya saling melengkapi.

Tahap metadata dan ekstraksi fitur juga tersedia sebagai `notebooks/preprocessing.ipynb`.
Jalankan **Run All** dari root proyek; keluarnya identik dengan dua skrip di `scripts/`.

Status per 2026-12-08.

## 1. Alur utama

```mermaid
flowchart TD
    A["Zenodo: Audio_Speech_Actors_01-24.zip<br/>208 MB"] --> B["data/raw/ravdess/<br/>1.440 WAV, 48 kHz"]
    B --> C["scripts/build_metadata.py<br/>parse nama file + header WAV"]
    C --> D["data/processed/metadata_ravdess.csv<br/>672 baris x 19 kolom"]
    B --> E["scripts/extract_features.py"]
    D --> E
    E --> F1["output/features_utterance.csv<br/>672 x 42 (vektor per file)"]
    E --> F2["output/features_frames.npz<br/>672 sekuens T x 13 (per frame)"]
    F1 --> G1["Baseline statis: SVM-RBF / Random Forest<br/>acc 0,671 / 0,635"]
    F2 --> G2["Pembanding selevel: GMM per kelas<br/>MFCC 13 per frame"]
    F2 --> G3["Metode utama: HMM per kelas<br/>GaussianHMM + Baum-Welch"]
    G1 --> H["Evaluasi GroupKFold per aktor<br/>akurasi, macro-F1, confusion matrix"]
    G2 --> H
    G3 --> H
    H --> I["Pembahasan + laporan"]
```

## 2. Detail ekstraksi fitur

```mermaid
flowchart LR
    W["WAV 48 kHz"] --> R["resample 16 kHz<br/>+ downmix mono"]
    R --> P["pre-emphasis alpha = 0,97"]
    R --> V["VAD<br/>top_db = 30"]
    R --> Y["YIN<br/>F0 60-400 Hz"]

    P --> FR["frame 25 ms<br/>hop 10 ms + Hamming"]
    FR --> ME["40 filter mel<br/>20-7.600 Hz"]
    ME --> LO["log"]
    LO --> DC["DCT"]
    DC --> MF["MFCC 13"]

    MF --> ST["statistik pada frame bersuara"]
    V --> ST
    Y --> ST
    R --> EN["RMS per frame<br/>-> dBFS"]
    EN --> ST

    ST --> U["Vektor utterance<br/>F0 5 + energi 4 + MFCC 26 + VAD 1"]
    MF --> SQ["Sekuens frame<br/>CMVN per file"]
```

## 3. Versi teks

```
Zenodo (zip 208 MB)
        |
        v
data/raw/ravdess/  --  1.440 WAV @ 48 kHz
        |
        +---------------------------+
        |                           |
        v                           v
build_metadata.py           extract_features.py
        |                           |
        v                           +--> features_utterance.csv (672x42) --> SVM / RF (baseline)
metadata_ravdess.csv  -----+        |
   (672x19)                 |        +--> features_frames.npz (672xTx13) --+--> GMM (pembanding)
                            |                                              +--> HMM (utama)
                            +----------------> GroupKFold per aktor <------+
                                                     |
                                                     v
                                   akurasi - macro-F1 - confusion matrix
```

## 4. Tahap dan status

| # | Tahap | Skrip / sumber | Keluaran | Status |
|---|---|---|---|---|
| 1 | Unduh dataset | Zenodo v1.0.0 | 1.440 WAV di `data/raw/ravdess/` | Selesai |
| 2 | Tabel metadata | `build_metadata.py` | `metadata_ravdess.csv` 672 x 19 | Selesai |
| 3 | Ekstraksi fitur | `extract_features.py` | `features_utterance.csv`, `features_frames.npz` | Selesai |
| 4 | Baseline statis | inline (sklearn) | SVM 0,671 / RF 0,635 | Selesai |
| 5 | Pembanding GMM | `notebooks/evaluasi_model.ipynb` | GMM 0,519 / macro-F1 0,514 | Selesai |
| 6 | Model HMM | `notebooks/evaluasi_model.ipynb` | HMM 0,411 / macro-F1 0,384 | Selesai |
| 7 | Ablasi fitur | belum ada | 3 fitur vs 33 fitur | Belum |
| 8 | Laporan | `HASIL_DAN_PEMBAHASAN.md` | sintesis hasil | Selesai (draf) |

## 5. Aturan yang mengikat alur

| Aturan | Alasan |
|---|---|
| Split **per aktor** (GroupKFold), bukan acak per file | Mencegah model menghafal identitas pembicara |
| WAV **tidak** dinormalisasi di disk | Kontras energi antar emosi tetap utuh |
| Energi di-centering per aktor | Membuang baseline gain rekaman |
| MFCC pakai CMVN hanya untuk sekuens GMM/HMM | Pada vektor utterance, mean justru membawa informasi |
| Laporan memakai **macro-F1**, bukan hanya akurasi | Kelas netral hanya 96 file vs 192 |
| Satu file duplikat dibuang | 672 -> 671 file efektif |

## 6. Reproduksi

```bash
mkdir -p data/raw
curl -L -o data/raw/Audio_Speech_Actors_01-24.zip \
  "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
cd data/raw && unzip Audio_Speech_Actors_01-24.zip -d ravdess && cd ../..
python scripts/build_metadata.py
python scripts/extract_features.py
```

Detail lengkap ada di `README.md`.
