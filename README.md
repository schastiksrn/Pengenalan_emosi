# Pengenalan Emosi Berdasarkan Suara

Klasifikasi **4 emosi** (netral, senang, sedih, marah) dari rekaman suara menggunakan
dataset **RAVDESS**. Metode utama: **HMM** pada deret frame MFCC. Pembanding selevel:
**GMM** pada input yang sama. Baseline statis: **SVM** dan **Random Forest** pada
vektor fitur per rekaman.

Proyek akhir mata kuliah Pengolahan Sinyal Digital.

Dokumen pendukung:

- [`HASIL_DAN_PEMBAHASAN.md`](HASIL_DAN_PEMBAHASAN.md) - tabel hasil, diagnostik HMM, keterbatasan
- [`ANALYSIS_STATE.md`](ANALYSIS_STATE.md) - status analisis, keputusan, kamus fitur
- [`FLOWCHART.md`](FLOWCHART.md) - flowchart dan alur data
- [`PPT_Presentasi_Emosi_Suara.pptx`](PPT_Presentasi_Emosi_Suara.pptx) - deck presentasi 15 slide

## Struktur folder

```
proyek_emosi_suara/
├── ANALYSIS_STATE.md          # status analisis, keputusan, temuan, kamus fitur
├── FLOWCHART.md               # flowchart dan alur data
├── HASIL_DAN_PEMBAHASAN.md    # sintesis hasil dan keterbatasan
├── PPT_Presentasi_Emosi_Suara.pptx  # deck presentasi
├── visualisasi_sinyal.ipynb   # grafik sinyal dan fitur
├── data/
│   ├── raw/                   # TIDAK di-commit (unduh sendiri)
│   │   ├── Audio_Speech_Actors_01-24.zip
│   │   └── ravdess/Actor_01..24/*.wav
│   ├── processed/
│   │   └── metadata_ravdess.csv
│   └── demo/
│       └── *.mp3              # audio contoh untuk GUI
├── notebooks/
│   ├── preprocessing.ipynb    # metadata + ekstraksi fitur (Run All)
│   ├── evaluasi_model.ipynb   # GMM, HMM, dan baseline
│   ├── audit_validasi.ipynb   # audit split dan near-duplicate
│   └── demo_presentasi.ipynb  # demo presentasi per model
├── scripts/
│   ├── build_metadata.py      # nama file + header WAV -> tabel metadata
│   ├── extract_features.py    # tabel metadata -> matriks fitur
│   ├── evaluate_models.py     # evaluasi GMM, HMM, SVM/RF
│   ├── make_flowchart.py      # pembuat flowchart.png
│   ├── make_ppt.py            # pembuat deck presentasi
│   └── demo_gui.py            # demo GUI tkinter
└── output/
    ├── features_utterance.csv # 672 x 42, untuk SVM/RF
    ├── features_frames.npz    # 672 sekuens (T x 13), tidak di-commit
    ├── figures/               # grafik sinyal dan fitur
    ├── model_evaluation/      # metrik, prediksi, confusion matrix
    └── demo_pipeline/         # model GMM/HMM untuk GUI
```

## 1. Prasyarat

Python 3.12.

```bash
pip install numpy pandas scipy scikit-learn librosa soundfile hmmlearn
```

Versi yang dipakai saat pengembangan: numpy 2.4.2, pandas 3.0.2, scipy 1.18.1,
scikit-learn 1.9.1, librosa 1.0.1, soundfile 0.14.0, hmmlearn 0.3.3.

## 2. Unduh dataset

Dataset **tidak** disimpan di repo ini karena ukurannya 208 MB.

1. Buka https://zenodo.org/records/1188976
2. Unduh **hanya** `Audio_Speech_Actors_01-24.zip` (208,5 MB), jangan unduh file video
3. Ekstrak ke `data/raw/ravdess/`

Lewat terminal. Perhatikan: folder `data/raw/` **tidak ada** setelah clone (folder kosong
tidak ikut tersimpan di git), jadi harus dibuat dulu.

```bash
# Git Bash
mkdir -p data/raw
curl -L -o data/raw/Audio_Speech_Actors_01-24.zip \
  "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
cd data/raw && unzip Audio_Speech_Actors_01-24.zip -d ravdess && cd ../..
```

```powershell
# PowerShell
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest -Uri "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1" `
  -OutFile data/raw/Audio_Speech_Actors_01-24.zip
Expand-Archive data/raw/Audio_Speech_Actors_01-24.zip -DestinationPath data/raw/ravdess
```

Kalau unduhan terputus di tengah jalan (sering terjadi, file 208 MB), ulangi dengan
resume, jangan mulai dari nol:

```bash
curl -L -C - -o data/raw/Audio_Speech_Actors_01-24.zip \
  "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
```

Cek ukuran file harus tepat **208.468.073 byte** sebelum ekstrak.

Hasil akhir yang benar:

```
data/raw/ravdess/Actor_01/03-01-01-01-01-01-01.wav
data/raw/ravdess/Actor_02/...
...
data/raw/ravdess/Actor_24/...
```

Cek jumlah file, harus **1.440**:

```bash
find data/raw/ravdess -name "*.wav" | wc -l
```

## 3. Jalankan

Buka `notebooks/preprocessing.ipynb` dari root proyek lalu **Run All**. Notebook ini
membangun metadata, mengekstrak fitur, dan menampilkan tabel serta ringkasan hasilnya.

Alternatif lewat terminal (keluaran identik), dari root proyek:

```bash
python scripts/build_metadata.py
python scripts/extract_features.py
```

Estimasi waktu: metadata < 1 menit, ekstraksi fitur ± 30 detik setelah warm-up.

Keluaran:

| Skrip | Keluaran |
|---|---|
| `build_metadata.py` | `data/processed/metadata_ravdess.csv`, 672 baris × 19 kolom |
| `extract_features.py` | `output/features_utterance.csv`, 672 × 42 |
| | `output/features_frames.npz`, 672 sekuens MFCC |

### Demo GUI

Aplikasi desktop untuk mencoba audio baru tanpa membuka notebook:

```bash
python scripts/demo_gui.py
```

Pilih audio, klik **Prediksi emosi**, lalu lihat prediksi GMM dan HMM beserta akurasi uji tiap model. Tombol **Putar** memakai `winsound`, jadi hanya tersedia di Windows.

## 4. Hasil

Evaluasi memakai prediksi out-of-fold pada 671 rekaman dengan GroupKFold 5-fold per aktor. Metrik utama adalah macro-F1 karena kelas netral hanya 96 file.

| Model | Representasi | Akurasi | Macro-F1 |
|---|---|---:|---:|
| SVM-RBF | 6 fitur pitch + energi | 0,566 | 0,563 |
| Random Forest | 6 fitur pitch + energi | 0,544 | 0,532 |
| GMM | MFCC 13 per frame | 0,519 | 0,514 |
| HMM left-to-right | MFCC 13 per frame | 0,411 | 0,384 |

GMM mengungguli HMM sebesar 0,130 macro-F1 pada input yang sama. Hasil ini menunjukkan HMM belum memanfaatkan urutan temporal secara efektif pada konfigurasi yang diuji. Baseline 36 fitur (SVM-RBF 0,671 / Random Forest 0,635) dihitung terpisah pada vektor utterance dan tidak dimasukkan ke tabel utama karena representasinya berbeda.

Sumber angka dan pembahasan: [`HASIL_DAN_PEMBAHASAN.md`](HASIL_DAN_PEMBAHASAN.md). Notebook evaluasi: `notebooks/evaluasi_model.ipynb`.

## 5. Arti kolom

Penjelasan lengkap tiap kolom ada di `ANALYSIS_STATE.md`, bagian **"Lampiran: Kamus Fitur"**.

Ringkasnya, 42 kolom dibagi:

| Kelompok | Jumlah | Isi |
|---|---|---|
| Metadata | 6 | file, actor_id, gender, emotion, intensity, is_duplicate |
| Pitch (F0) | 5 | median, mean, std, range, relatif-semiton |
| Energi | 4 | mean, std, range (dB), ter-centering per aktor |
| MFCC | 26 | 13 koefisien × (mean, std) |
| VAD | 1 | voiced_ratio |


## 6. Catatan penting

- **Jangan commit `data/raw/`.** GitHub menolak file > 100 MB; zip dataset 208 MB.
  `.gitignore` sudah mengatur ini.
- **Split harus per aktor**, bukan acak per file. Rekaman dari aktor yang sama muncul
  di latih dan uji akan membuat akurasi naik palsu.
- **Kelas tidak seimbang**: netral 96 file, tiga kelas lain 191-192 setelah duplikat dibuang.
  Laporkan macro-F1, bukan hanya akurasi.
- **Lisensi data**: RAVDESS CC BY-NC-SA 4.0, non-komersial, wajib atribusi.
  Jangan mengunggah ulang audionya.

## 7. Referensi

Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of
Emotional Speech and Song (RAVDESS). *PLoS ONE*, 13(5), e0196391.

Prasetio, B. H., Kurniawan, W., & Ichsan, M. H. H. (2017). Pengenalan Emosi
Berdasarkan Suara Menggunakan Algoritma HMM. *Jurnal Teknologi Informasi dan
Ilmu Komputer*, 4(3), 168–172. https://doi.org/10.25126/jtiik.201743339
