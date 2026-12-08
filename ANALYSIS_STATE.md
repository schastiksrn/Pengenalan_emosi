# Analysis State: Tugas Akhir DSP

**Judul:** Pengenalan Emosi (Marah, Bahagia, Netral, Sedih) Berdasarkan Suara Menggunakan Ekstraksi Fitur MFCC Berbasis Hamming Window dan FFT dengan Klasifikasi Hidden Markov Model (HMM)

**Schema version:** 1.0
**Last updated:** 2026-12-08
**Status:** In progress
**Current phase:** Evaluation
**Analysis type:** EXPLORATORY
**Decision owner / Stakeholder:** Mahasiswa (pemilik proyek); dosen pengampu sebagai penilai
**Primary notebook / script:** `notebooks/preprocessing.ipynb` (fitur); `notebooks/evaluasi_model.ipynb` (evaluasi GMM/HMM)
**Last completed cell:** `notebooks/evaluasi_model.ipynb` (sel evaluasi out-of-fold)
**Last checkpoint at cell:** hasil 671 file tersimpan di `output/model_evaluation/`
**Data snapshot:** RAVDESS `Audio_Speech_Actors_01-24.zip` (208.468.073 byte, HTTP 200) diunduh 2026-12-01 ke `data\raw\`; 1.440 WAV terverifikasi di `data\raw\ravdess\`, subset 4 kelas = 672 file

**Project root:** `E:\PSD\proyek_emosi_suara\` — `data\raw\` (zip + 1.440 WAV), `data\processed\` (tabel metadata), `scripts\`, `output\` (fitur & model)

## Objective and Analytical Questions

**Primary business decision / question:**
Menentukan apakah emosi dapat dikenali dari suara menggunakan HMM pada dataset RAVDESS untuk **4 kelas** (netral, senang, marah, sedih)? 

**Unit of analysis (Grain):**
Satu baris = satu file rekaman (bukan frame, bukan sampel). Target **672 baris** = subset RAVDESS `modality=03` (audio-only), `channel=01` (speech), dengan emosi 01 (netral), 03 (senang), 04 (sedih), 05 (marah). File RAVDESS lain tetap tersedia (1.440 total) bila eksperimen diperluas ke 8 kelas.

**Key metrics & definitions:**
- Akurasi = jumlah prediksi benar / jumlah total file uji
- Macro-F1 = rata-rata F1 antar kelas (wajib, karena kelas netral hanya 96 file vs 192 file untuk tiga kelas lain)
- Confusion matrix 4×4 (utama); 8×8 hanya bila eksperimen diperluas
- Protokol split: GroupKFold berdasarkan `actor_id`, bukan split acak per file

**Scope & population boundaries:**
24 aktor profesional, 2 kalimat tetap, Inggris Amerika Utara, WAV mono 48 kHz 16-bit, durasi 3–5 detik. Emosi yang dipakai: **netral (01), senang (03), sedih (04), marah (05)** — empat dari delapan emosi RAVDESS. Di luar cakupan: emosi tenang (02), takut (06), jijik (07), terkejut (08), modalitas video, subset nyanyian, emosi spontan.

## Data Inventory

| Source | Metadata / Grain | Time Coverage | Sensitivity | Quality / Exploration Status |
|---|---|---|---|---|
| `data\raw\ravdess\` (hasil ekstrak `Audio_Speech_Actors_01-24.zip`, Zenodo v1.0.0, lisensi CC BY-NC-SA 4.0) | **1.440 WAV** terverifikasi (24 folder aktor × 60); **subset 4 kelas 672 file**; 1 baris = 1 rekaman | Tanpa dimensi waktu | PUBLIC | **VERIFIED 2026-12-01** — header & level sudah diukur (lihat cell ledger) |
| `E:\PSD\yusrian,+339-1003-1-CE.pdf` | 5 halaman; jurnal acuan (JTIIK 2017) | 2017 | PUBLIC | Sudah dibaca; bagian metode diringkas |
| `data\processed\metadata_ravdess.csv` | 672 baris × 19 kolom; 1 baris = 1 file (subset 4 kelas) | — | PUBLIC | **DIBANGUN 2026-12-01** dari `build_metadata.py`; 1 baris ditandai duplikat |
| Korpus emosi bahasa Indonesia | Belum diidentifikasi | — | INTERNAL | NOT STARTED — prasyarat untuk pertanyaan lintas bahasa |

## Progress & Cell Ledger

| Stage | Status | Cell / Source | Key Observed Evidence (Bold Numbers) |
|---|---|---|---|
| Data quality & grain validation | **Completed** | `data\raw\ravdess\` (cek header + level, 672 file) | 1.440 WAV total; subset 672 = 24 aktor × 28 (netral 4, lainnya 8 per aktor). SR **48.000 Hz di semua 672** file; 16-bit; durasi **min 3,07 / median 3,67 / max 5,11 s**, tidak ada file < 2 s. **Clipping: 0 file** (peak median per kelas: netral 0,04; sedih 0,06; senang 0,16; marah 0,37). RMS median: netral **−47,3 dBFS**, sedih **−44,5**, senang **−36,4**, marah **−29,7** → sebaran level ±17 dB antar kelas. **1 file stereo** di subset (`Actor_20\03-01-03-01-02-01-20.wav`; 5 stereo di seluruh 1.440). **1 pasang duplikat identik** (MD5 sama): `Actor_07\03-01-03-01-02-01-07.wav` = `...-02-02-07.wav` |
| Tabel metadata (parse nama file + level) | **Completed** | `scripts\build_metadata.py` → `data\processed\metadata_ravdess.csv` | **672 baris × 19 kolom**: file, filename, actor_id, gender, emotion(+code), intensity(+code), statement, repetition, sr, n_channels, duration_s, peak, rms_dbfs, rms_dbfs_actor_centered, clip_share, md5, is_duplicate. Gender seimbang **336 pria / 336 wanita**; tiap aktor punya keempat emosi. **Konfound intensitas terkonfirmasi**: netral hanya punya intensitas `normal`, tiga kelas lain 96 `normal` + 96 `kuat` |
| Univariate & distribution profiling | **Completed** | `output\features_utterance.csv` | F0 median per gender: pria **154,7 Hz**, wanita **238,0 Hz**. `voiced_ratio` 0,44–0,46 di semua kelas. F0 relatif (semiton, median): marah **+1,59**, senang **+1,15**, sedih **−0,93**, netral **−3,14**. Energi ter-centering per aktor (median dB): marah **+9,67**, senang **+3,32**, sedih **−5,37**, netral **−5,70** |
| Bivariate / subgroup segmentation | **Completed** | `output\features_utterance.csv` | Urutan arousal konsisten: marah > senang > sedih ≈ netral, baik pada F0 relatif maupun energi. Pemisahan netral vs sedih hampir nol (−5,70 vs −5,37 dB) → prediksi H-003 |
| Feature extraction (prosodik + spektral) | **Completed** | `scripts\extract_features.py` → `output\features_utterance.csv`, `output\features_frames.npz` | Utterance **672 × 42** (F0 5 fitur, energi 4, MFCC mean/std 26, metadata 6, sisanya turunan); sekuens HMM **672** array, total **113.736 frame** (min 107 / median 165 / max 274). Tidak ada NaN maupun inf |
| Baseline statis (SVM & RF, GroupKFold 5-fold per aktor) | **Completed** | `cross_val_predict`, 671 file (duplikat dibuang), 36 fitur | **SVM-RBF akurasi 0,671 / macro-F1 0,645**; **RF akurasi 0,635 / macro-F1 0,605** (peluang acak 0,25; kelas mayoritas 0,286). Kesalahan terbesar: netral→sedih **31**, senang→sedih 31, sedih→senang 30, senang→marah 28 |
| Pembanding selevel HMM (GMM pada frame MFCC) | **Completed** | `notebooks/evaluasi_model.ipynb`; `output\model_evaluation\` | GroupKFold 5-fold per aktor, 671 file; nested GroupKFold 2-fold memilih 5 komponen di semua outer fold. Notebook `notebooks/evaluasi_model.ipynb`; GMM akurasi **0,519 / macro-F1 0,514**; HMM left-to-right 5-state **0,411 / 0,384**. Dengan batas 100 iterasi, **19/20** model outer-fold memenuhi toleransi 0,01; satu fit masih mencapai batas. Per-class dan per-fold tersimpan di `output\model_evaluation\`. |
| Baseline pitch + energi (SVM-RBF & RF) | **Completed** | `notebooks/evaluasi_model.ipynb`; enam fitur prosodik | Split sama; SVM class-balanced **0,566 / macro-F1 0,563**; RF class-balanced **0,544 / 0,532** (hasil kini juga dapat direproduksi dari notebook evaluasi). Eksperimen ini tidak mengganti baseline 36 fitur di atas. |
| Demo presentasi audio | **Completed** | `notebooks/demo_presentasi.ipynb`; `output\demo_pipeline\` | GMM 5 komponen dan HMM 5 state per kelas dilatih pada 671 rekaman. Notebook menampilkan tabel performa empat model, prediksi out-of-fold keempat model untuk satu file RAVDESS, lalu prediksi GMM dan HMM untuk audio baru. Audio contoh 1,33 detik berbahasa Indonesia diprediksi **sedih** oleh GMM dan **netral** oleh HMM. SVM/RF tidak dijalankan untuk audio baru karena fiturnya memerlukan baseline aktor. |
| Root-cause & decomposition | N/A | — | Tidak ada KPI yang turun; mode bukan diagnostik |
| Statistical validation & traps check | Partial | `notebooks/audit_validasi.ipynb` | SVM GroupKFold vs stratified random 5-fold: macro-F1 **0,563 vs 0,577**; random split memiliki 24 aktor overlap di setiap fold. Hasil satu seed; belum membuktikan sebab-akibat. Near-duplicate screen dilakukan; kandidat waveform teratas belum didengar satu per satu. |
| Executive synthesis & recommendations | **Completed** | `HASIL_DAN_PEMBAHASAN.md` | Sintesis hasil, diagnostik HMM, keterbatasan, dan kesimpulan |

## Hypotheses & Findings Ledger

| ID | Type | Statement | Evidence / Cell | Status |
|---|---|---|---|---|
| H-001 | Hypothesis | Fitur prosodik (pitch/F0, energi) lebih tahan terhadap perbedaan bahasa dibanding fitur spektral (MFCC), sehingga transfer Inggris→Indonesia lebih baik pada pipeline prosodik. | Sintesis literatur; belum diuji pada data | Unresolved |
| H-002 | Hypothesis | Split acak per file menghasilkan akurasi lebih tinggi daripada split per aktor, karena model menghafal identitas pembicara (kebocoran). | SVM pitch+energi: macro-F1 random **0,577** vs aktor **0,563** (+0,014); semua fold random mencampur **24 aktor** train/test. Satu seed; efek kecil dan tidak cukup untuk menyimpulkan model menghafal identitas. | supported |
| H-003 | Hypothesis | Kelas netral paling sering tertukar dengan kelas sedih karena keduanya berenergi rendah dan ber-F0 rendah, sehingga jarak prosodiknya kecil. | Baseline SVM: netral→sedih **31** kesalahan (sel terbesar di confusion matrix); median energi ter-centering netral −5,70 vs sedih −5,37 dB | Supported |
| H-004 | Hypothesis | Akurasi pada uji lintas bahasa (Inggris→Indonesia) turun signifikan dibanding uji dalam bahasa yang sama. | Sintesis literatur cross-corpus SER; belum diuji | Unresolved |
| H-005 | Hypothesis | Klip film mengandung musik latar dan efek suara; tanpa penyaringan, fitur energi dan MFCC didominasi BGM sehingga akurasi turun dan emosi tertukar. | Opsi klip film tidak dipakai; RAVDESS direkam studio tanpa BGM | Weakened |
| H-006 | Hypothesis | HMM terlatih pada deret frame MFCC (Baum-Welch, emisi Gaussian) mengungguli GMM pada frame MFCC yang sama dan baseline vektor utterance (SVM-RBF 0,671) karena memanfaatkan dinamika temporal. | GroupKFold 5-fold per aktor: HMM **0,411 akurasi / 0,384 macro-F1**, GMM **0,519 / 0,514**; HMM di bawah baseline statis 36 fitur SVM **0,671 / 0,645** dari eksperimen lama. Notebook evaluasi dengan batas 100 iterasi: **19/20** fit HMM memenuhi toleransi 0,01, satu mencapai batas; macro-F1 HMM tetap di bawah GMM. Skor per kelas/fold dan confusion matrix tersimpan di `output\model_evaluation\`. | contradicted |

## Exploration Coverage

| Area | Status | Cell / Evidence | Gap |
|---|---|---|---|
| Grain & keys (1 file = 1 baris, nama file unik) | **Completed** | 672 baris; semua nama 7 segmen valid | Tidak ada nama file rusak |
| Konsistensi metadata vs isi file | **Completed** | Hitung per kode emosi | netral 96, senang/sedih/marah 192 masing-masing — cocok dengan metadata Zenodo |
| Tabel metadata gabungan (metadata + level audio) | **Completed** | `metadata_ravdess.csv` | 672×19; siap dipakai untuk profiling dan split |
| Sampling rate | **Completed** | Header 672 file | 48.000 Hz seluruhnya (0 anomali) |
| Clipping (share \|x\| ≥ 0,99) | **Completed** | Peak per file | **0 file** ter-clip; peak tertinggi hanya 0,37 → rekaman sangat konservatif levelnya |
| Near-silence / dead channel | **Completed** | RMS per file | Tidak ada kanal mati; RMS terendah −63,7 dBFS (`Actor_09\03-01-04-...-09.wav`) tapi peak tetap > 0,01 |
| Distribusi durasi | **Completed** | 672 file | min 3,07 s / median 3,67 s / max 5,11 s; tidak ada file < 2 s |
| Duplikat & near-duplikat | Partial | MD5 seluruh 1.440; MFCC-DTW pada 912 pasangan subset; waveform pada 5 kandidat teratas | 1 pasang identik (Actor_07) terkonfirmasi. Lima pasangan non-identik teratas punya korelasi waveform **0,156–0,327** vs **1,000** untuk pasangan identik; belum ada near-duplicate tambahan yang terkonfirmasi. Kandidat bisa didengar manual bila eksklusi diperlukan. |
| Keseimbangan kelas | **Verified** | Hitung per kode emosi | netral **96** vs senang/sedih/marah **192** masing-masing (1:2); penanganan belum diputuskan |
| Cakupan aktor | **Verified** | Hitung per aktor | 24 aktor × **28** file, tiap aktor punya keempat emosi → GroupKFold aman |
| Kebocoran split | **Verified** | `notebooks/audit_validasi.ipynb` | Random split mencampur aktor yang sama pada train/test; GroupKFold menjaga overlap **0**. |
| Kesesuaian lintas bahasa | Not started | — | Belum ada korpus emosi bahasa Indonesia |
| Preprocessing & parameter audio (resample, pre-emphasis, window, VAD, CMVN) | **Implemented** | `scripts\extract_features.py` | Resample 16 kHz, pre-emphasis α=0,97, frame 25 ms (400) / hop 10 ms (160), Hamming, n_fft 512, 40 mel, 13 MFCC, VAD top_db 30, F0 via YIN 60–400 Hz |
| Ekstraksi fitur & kualitas matriks | **Completed** | `output\features_utterance.csv`, `output\features_frames.npz` | 672 × 42; **0 NaN, 0 inf**; 672 sekuens frame, 113.736 frame total; CMVN terverifikasi (mean 0, std 1 per koefisien) |
| Baseline klasifikasi | **Completed** | GroupKFold 5-fold per aktor, 671 file | SVM-RBF **0,671** akurasi / **0,645** macro-F1; RF 0,635 / 0,605 |
| Kebocoran split | Partial | `notebooks/audit_validasi.ipynb`; SVM pitch+energi | Random vs actor macro-F1 **0,577 vs 0,563**; selisih kecil, satu seed, interpretasi masih terbatas. |
| Opsi korpus klip film Indonesia | Not started | — | Tidak dipakai (dataset dikunci RAVDESS); dicatat sebagai alternatif bila butuh data berbahasa Indonesia |

## Key Decisions & Assumptions

| Date | Decision / Metric Rule | Evidence / Rationale | Impact on Conclusions |
|---|---|---|---|
| 2026-11-24 | Pakai subset audio-only speech (1.440 file), bukan video atau nyanyian | Kebutuhan DSP murni; ukuran unduh 208,5 MB | Rendah |
| 2026-11-24 | Split berdasarkan aktor (GroupKFold), bukan acak per file | Mencegah kebocoran identitas pembicara; paper acuan tidak melaporkan protokol split | Tinggi |
| 2026-11-25 | **Dataset dikunci: RAVDESS**, eksperimen utama **4 kelas** (netral, senang, sedih, marah) — 672 file. Subset 3 kelas (netral, senang, marah) tetap dipakai untuk perbandingan langsung dengan paper acuan | Keputusan kelompok: RAVDESS dipilih karena label bersih dan siap pakai; kelas sedih ditambahkan di atas 3 kelas paper agar tugas tidak sekadar replikasi dan tetap terkendali (4 kelas, bukan 8) | Tinggi |
| 2026-11-24 | Acuan utama hanya jurnal Sinta 2 (JTIIK 2017); kandidat Sinta 3 tidak dipakai sebagai acuan utama | Syarat dosen: minimal Sinta 2 | Sedang |
| 2026-11-25 | Pipeline utama memakai pre-emphasis (α=0,97), frame 25 ms / hop 10 ms, window Hamming, VAD, dan CMVN; LPF 3,5 kHz hanya dipakai untuk mereplikasi paper | Paper acuan tidak melaporkan pre-emphasis, window, VAD, maupun normalisasi fitur; batas 3,5 kHz berpotensi menghapus informasi frekuensi tinggi yang membedakan marah dan bahagia | Tinggi |
| 2026-12-01 | Buang satu file dari pasangan duplikat identik (Actor_07, senang, kalimat 2) → 671 file efektif | MD5 identik; dua salinan tidak menambah informasi dan berisiko dobel-hitung | Rendah |
| 2026-12-01 | **File WAV tidak dinormalisasi** — raw tetap di `data\raw\ravdess\`. Normalisasi hanya dilakukan di tahap fitur: energi di-*centering* terhadap median RMS per aktor, MFCC dinormalisasi CMVN per file, F0 dinyatakan relatif terhadap baseline pembicara | Peak-normalisasi per file akan menghapus kontras energi antar emosi (marah vs netral) yang justru informatif, sementara gain antar aktor dibuang oleh centering per aktor — sejalan dengan split GroupKFold. F0 dan formant tidak sensitif terhadap gain, jadi tidak perlu normalisasi amplitudo. Gain hanya menggeser c0 MFCC, sehingga CMVN cukup | Tinggi |
| 2026-12-01 | File stereo di subset (`Actor_20\03-01-03-01-02-01-20.wav`) di-downmix ke mono (rata-rata kanal) saat pemuatan | Dokumentasi RAVDESS menyatakan mono, tetapi 5 file di arsip ternyata 2 kanal | Rendah |
| 2026-12-01 | Representasi fitur dibedakan: vektor utterance memakai MFCC **mean+std tanpa CMVN**, sekuens HMM memakai MFCC 13 **dengan CMVN per file** | CMVN per file membuat mean tiap koefisien menjadi 0, sehingga vektor utterance kehilangan informasi envelope spektral; pada deret frame, variasi temporal tetap ada sehingga CMVN aman dan menghapus gain/kanal | Sedang |
| 2026-12-01 | F0 diestimasi dengan **YIN** (60–400 Hz) pada sinyal asli, bukan cepstrum seperti paper acuan | YIN lebih stabil untuk F0 60–400 Hz; paper memakai puncak cepstrum dengan asumsi 250 Hz yang tidak dijustifikasi | Sedang |
| 2026-12-02 | Judul proyek memakai **ekstraksi fitur MFCC berbasis Hamming Window dan FFT** dengan HMM sebagai pengklasifikasi | Revisi dosen agar metode PSD terlihat di judul; Hamming dan FFT memang dipakai di pipeline MFCC, bukan label tambahan | Rendah |
| 2026-12-02 | Pembanding utama HMM ditetapkan **GMM**; SVM/RF tetap sebagai baseline statis | Revisi dosen: pembanding harus selevel dan punya dasar literatur. GMM memakai frame MFCC yang sama dan setara HMM satu state, sehingga selisih performa mengisolasi pemodelan temporal (Sun dkk., 2012; Schuller dkk., 2003) | Tinggi |

## Blockers, Limitations & Next Analytical Step

- **Data limitations:** RAVDESS adalah emosi akting (posed) berbahasa Inggris dengan dua kalimat tetap; tidak ada korpus emosi berbahasa Indonesia yang teridentifikasi, sehingga H-001 dan H-004 belum dapat diuji secara empiris.
- **Catatan metodologis atas paper acuan (JTIIK 2017):** preprocessing yang dilaporkan hanya LPF cut-off 3,5 kHz, filter FIR, segmentasi 10 ms, LPC, dan DFT. Tidak ada pre-emphasis, windowing, VAD, normalisasi amplitudo, maupun CMVN; sampling rate sumber, orde FIR, orde LPC, dan protokol pembagian data tidak dilaporkan. Akibatnya hasil 86,66% tidak dapat direproduksi persis. Batas 3,5 kHz juga berpotensi membuang energi 4–8 kHz yang relevan untuk membedakan marah dan bahagia — dua kelas yang justru tertukar pada pengujian paper tersebut. Selain itu, paper tidak menjalankan Baum–Welch, forward algorithm, maupun Viterbi: probabilitas transisi ditetapkan manual (Gambar 8) dan klasifikasi pada dasarnya adalah ambang F0 250 Hz ditambah tabel probabilitas. Angka probabilitas yang dilaporkan (0,196; 0,254; 0,045) tidak berjumlah 1, sehingga tidak dapat diperlakukan sebagai posterior.
- **Current blocker:** Tidak ada. Dataset sudah lokal dan lolos gerbang kualitas dasar; yang tersisa adalah pekerjaan analisis.
- **Temuan kualitas data (2026-12-01):** (1) tidak ada clipping sama sekali, tetapi level antar kelas berbeda ±17 dB — perlu keputusan normalisasi sebelum ekstraksi fitur; (2) satu pasang file identik (MD5) pada Actor_07; (3) satu file stereo di subset; (4) near-duplikat antar repetisi belum diperiksa dan masih berpotensi menjadi sumber kebocoran bila split tidak per aktor; (5) centering energi per aktor menurunkan std RMS dari **9,57 dB → 9,15 dB** (baseline antar aktor std 4,03 dB) sementara pemisahan kelas tetap utuh: median ter-centering netral **−5,92 dB**, sedih **−5,06**, senang **+3,08**, marah **+9,59**.
- **Exact next step:** Tidak ada blocker. Pekerjaan berikutnya adalah eksperimen lanjutan HMM (fitur T×15 yang menyertakan F0/energi per frame, MFCC delta, atau variasi jumlah state) untuk menguji apakah keterbatasan dinamika temporal bisa diperbaiki; ablasi fitur 3 vs 33 fitur juga belum dijalankan. Hasil evaluasi saat ini tersedia di `HASIL_DAN_PEMBAHASAN.md`.

## Perbandingan metodologi dengan paper acuan

Acuan: Prasetio, Kurniawan, Ichsan (2017), *Pengenalan Emosi Berdasarkan Suara Menggunakan Algoritma HMM*, JTIIK 4(3), 168–172. Bagian metode (hlm. 171) menyebut tiga fitur — pitch, energi, formant — dan menyatakan: "Ketiga fitur tersebut dihitung nilai mean-nya." Jadi ringkasan per rekaman hanya berupa mean. Pipeline kita mempertahankan mean, lalu menambah ukuran dispersi dan bentuk; beberapa langkah lain juga sengaja diubah.

| Aspek | Paper acuan | Pipeline kita | Alasan |
|---|---|---|---|
| Ringkasan fitur per rekaman | Mean saja untuk pitch, energi, formant | Mean **+ std + range + median + nilai relatif**; MFCC diambil mean **dan** std per koefisien (26 kolom) | Mean membuang dinamika. `f0_std_hz` marah 66,3 vs netral 40,2 dan `f0_range_hz` marah 232,5 vs netral 98,4 — variasi nada justru pembeda utama. `mfcc_std_i` mencatat seberapa bentuk spektrum berubah sepanjang ucapan |
| Fitur spektral | Formant = puncak DFT sinyal LPC | MFCC 13 (c0–c12), mean+std untuk utterance dan deret frame ber-CMVN untuk HMM | MFCC merangkum seluruh envelope spektrum; formant hanya puncaknya dan sudah termuat tersirat di c2–c4. Tracker formant lebih sensitif terhadap orde LPC dan tracking antar-frame. Ini bukan replikasi setara dengan paper (lihat bagian Catatan pemakaian) |
| Estimasi pitch | Puncak cepstrum, dengan asumsi F0 ≈ 250 Hz | YIN, 60–400 Hz, pada sinyal asli | Asumsi 250 Hz tidak dijustifikasi; YIN lebih stabil pada rentang F0 tersebut. Pre-emphasis sengaja dilewati pada jalur F0 karena merusak periode |
| Energi | Amplitudo dikuadratkan setelah LPF 3,5 kHz + FIR | RMS dB dari sinyal asli, plus std, range, dan `rms_mean_actor_centered` | Energi adalah pembeda kuat: median marah −31,7 dB vs netral −47,8 dB. Centering per aktor membuang gain pembicara tanpa menghapus kontras antar emosi; peak-normalisasi per file justru akan menghapusnya |
| Frame dan filtering | Segmentasi 10 ms, LPF cut-off 3,5 kHz + FIR | Resample 16 kHz, pre-emphasis α=0,97, frame 25 ms / hop 10 ms, Hamming, VAD `top_db=30`; LPF 3,5 kHz hanya untuk replikasi | Batas 3,5 kHz berpotensi membuang energi 4–8 kHz yang relevan untuk membedakan marah dan bahagia. Paper tidak melaporkan sample rate, orde FIR, maupun orde LPC |
| Normalisasi | Tidak dilaporkan | WAV mentah tidak diubah; energi di-center per aktor, F0 dinyatakan dalam semiton terhadap median aktor, MFCC ber-CMVN per file pada jalur HMM | Gain antar aktor dibuang di tahap fitur, bukan dengan mengubah audio, sehingga kontras emosi tetap utuh dan kompatibel dengan split per aktor |
| Pembagian data | Tidak dilaporkan | GroupKFold 5-fold per aktor; duplikat identik dibuang | Mencegah rekaman dari aktor yang sama bocor ke data uji |
| Pemodelan HMM | Matriks transisi ditetapkan manual; state "fitur berubah/tetap"; klasifikasi berdasarkan mode fitur; tidak ada Baum–Welch, forward, maupun Viterbi | Satu `GaussianHMM` per kelas, state left-to-right, transisi dipelajari dari data, klasifikasi $\arg\max_c P(O \mid \lambda_c)$ via forward algorithm | Probabilitas yang dilaporkan paper (0,196; 0,254; 0,045) tidak berjumlah 1 sehingga bukan posterior; hasil 86,66% tidak dapat direproduksi persis. Kita memakai prosedur yang bisa dijalankan ulang dan diuji pada split yang sama dengan baseline |
| Kelas dan sumber data | 3 emosi (marah, bahagia, netral) dari rekaman film | RAVDESS 4 emosi (netral, senang, sedih, marah); subset 3 kelas tetap tersedia untuk perbandingan langsung | Label RAVDESS bersih; penambahan kelas sedih membuat tugas bukan sekadar replikasi |

Ringkasnya: perbedaan utama bukan sekadar "mean vs mean+std", melainkan **mean saja → statistik yang mempertahankan variasi temporal**, disertai normalisasi per aktor, split yang bocor-aman, dan HMM yang benar-benar dilatih. Karena itu angka 86,66% paper bukan patokan yang bisa dibandingkan langsung dengan 0,671 kita; patokan kita adalah baseline SVM/RF pada split aktor yang sama.

## Rencana pembanding model

Revisi dosen: pembanding harus selevel dan punya dasar literatur. Keputusan: **GMM menjadi pembanding utama HMM**; SVM/RF tetap dilaporkan sebagai baseline statis, bukan lawan utama.

### Mengapa GMM

GMM dan HMM memakai input yang sama: deret frame MFCC 13 dengan CMVN per file. GMM memodelkan distribusi setiap frame tanpa transisi state; HMM menambahkan transisi. Secara formal GMM adalah HMM satu state, sehingga selisih performa dapat diatribusikan ke pemodelan dinamika temporal, bukan ke perbedaan fitur atau split.

Ini bukan pembanding lemah. Sun dkk. (2012) membandingkan HMM dan GMM pada MFCC untuk 6 emosi bahasa Mandarin dan melaporkan GMM unggul bila akurasi dan biaya komputasi dipertimbangkan, dengan akurasi tertinggi 72,34%. Schuller dkk. (2003) membandingkan HMM frame-level dengan GMM statistik global; Wagner dkk. (2007) merangkumnya sebagai GMM 86,8% vs HMM 77,8% pada setup tersebut. Artinya HMM tidak dijamin menang, dan itu justru membuat perbandingan ini jujur.

### Mengapa SVM/RF bukan pembanding utama

SVM/RF menerima vektor mean/std per utterance, bukan sekuens frame. Perbedaan performanya mencampur dua hal: jenis classifier dan representasi input. Karena itu SVM/RF tetap berguna sebagai kontrol statis (0,671), tetapi bukan lawan selevel HMM. Wagner dkk. (2007) menunjukkan HMM dan SVM pada statistik global bisa setara di level utterance, sementara HMM unggul di unit pendek.

### Protokol perbandingan

1. Data dan split sama: 671 file, GroupKFold 5-fold per aktor; duplikat dibuang.
2. Representasi sama: MFCC 13 per frame, CMVN per file, hanya frame bersuara.
3. GMM: satu model per kelas, kovarians diagonal, jumlah komponen ditetapkan atau disamakan dengan HMM; skor utterance = rata-rata log-likelihood frame; prediksi = kelas dengan skor tertinggi.
4. HMM: satu model per kelas, 3 atau 5 state left-to-right, emisi Gaussian; skor prediksi = log-likelihood forward per frame.
5. Jumlah komponen/state dipilih di dalam data latih dengan GroupKFold 2-fold; aktor uji outer tidak disentuh. HMM memakai batas 100 iterasi; 19/20 fit outer-fold memenuhi toleransi dan satu mencapai batas.
6. Laporkan akurasi, macro-F1, confusion matrix, dan waktu evaluasi CV.

### Status

Selesai sebagai evaluasi awal. GMM **0,519 / 0,514 macro-F1** mengungguli HMM **0,411 / 0,384** pada konfigurasi ini; SVM dan RF pitch+energi masing-masing mencapai macro-F1 **0,563** dan **0,532**. Hasil tersedia di `output\model_evaluation\`; HMM masih belum konvergen pada satu fit outer-fold (batas 100 iterasi); pada run ini macro-F1 HMM **0,384**, di bawah GMM **0,514**.

### Referensi pembanding

- Sun, M., Jiang, B., & Yuan, J. (2012). Vocal emotion recognition based on HMM and GMM for Mandarin speech. *International Journal of Education and Management Engineering*, 2(3), 25–31. https://doi.org/10.5815/ijeme.2012.03.04
- Schuller, B., Rigoll, G., & Lang, M. (2003). Hidden Markov model-based speech emotion recognition. *ICASSP 2003*, II-1–4. https://doi.org/10.1109/ICASSP.2003.1202279
- Wagner, J., Vogt, T., & André, E. (2007). A systematic comparison of different HMM designs for emotion recognition from acted and spontaneous speech. *ACII 2007*, LNCS, 114–125. https://doi.org/10.1007/978-3-540-74889-2_11
- Wöllmer, M., dkk. (2010). Context-sensitive multimodal emotion recognition from speech and facial expression using bidirectional LSTM modeling. *Interspeech 2010*.

## Lampiran: Kamus Fitur

Sumber: `scripts\extract_features.py` → `output\features_utterance.csv` (672 × 42).

**Parameter tetap:** resample 16 kHz mono, pre-emphasis α=0,97 (khusus jalur MFCC), frame 25 ms (400 sampel), hop 10 ms (160), window Hamming, `n_fft` 512, 40 filter mel 20–7.600 Hz, 13 koefisien MFCC, VAD `top_db=30`. Semua statistik dihitung **hanya pada frame bersuara**, bukan seluruh file.

### A. Metadata (6 kolom)

| Kolom | Definisi |
|---|---|
| `file` | path relatif terhadap `data\raw\ravdess\` |
| `actor_id` | 1–24; ganjil pria, genap wanita (unit independen untuk split) |
| `gender` | pria / wanita, diturunkan dari `actor_id` |
| `emotion` | label kelas: netral, senang, sedih, marah |
| `intensity` | normal / kuat (netral hanya punya `normal`) |
| `is_duplicate` | 1 = salinan identik (MD5 sama) dengan file lain; 1 baris bertanda |

### B. Pitch / F0 — 5 kolom

Diestimasi dengan **YIN** (`fmin=60`, `fmax=400`, `frame_length=1024`) pada sinyal asli, karena pre-emphasis merusak estimasi periode.

| Kolom | Definisi | Satuan | Median per kelas (netral/senang/sedih/marah) |
|---|---|---|---|
| `f0_median_hz` | nilai tengah F0 frame bersuara; tahan outlier | Hz | 171 / 229 / 192 / 238 |
| `f0_mean_hz` | rata-rata F0; sensitif terhadap frame salah deteksi | Hz | — |
| `f0_std_hz` | simpangan baku F0 = **kegoyangan nada** | Hz | 40,2 / 57,6 / 55,8 / **66,3** |
| `f0_range_hz` | p95 − p05 = **rentang nada** | Hz | 98,4 / 184,3 / 181,8 / **232,5** |
| `f0_rel_semitone` | $12\log_2(F_0 / F_{0,\text{baseline aktor}})$; baseline = median `f0_median_hz` per aktor | semiton | −3,14 / +1,15 / −0,93 / **+1,59** |

Catatan: `f0_median_hz` dan `f0_mean_hz` sengaja keduanya ada — selisih besar antara keduanya menandakan ada frame yang salah dianggap bersuara.

### C. Energi — 4 kolom

RMS per frame dari **sinyal asli** (sebelum pre-emphasis), dikonversi $20\log_{10}(\text{RMS})$.

| Kolom | Definisi | Satuan | Median per kelas |
|---|---|---|---|
| `rms_mean_db` | level rata-rata | dBFS | −47,8 / −37,2 / −45,7 / **−31,7** |
| `rms_std_db` | variasi kenyaringan sepanjang ucapan | dB | 7,19 / 7,37 / 7,43 / 7,79 |
| `rms_range_db` | p95 − p05 | dB | 22,8 / 23,3 / 23,9 / 24,8 |
| `rms_mean_actor_centered` | `rms_mean_db` − median RMS aktor; membuang baseline gain | dB | −5,70 / +3,32 / −5,37 / **+9,67** |

### D. MFCC — 26 kolom

MFCC = Mel-Frequency Cepstral Coefficients: ringkasan **bentuk envelope spektral** (bentuk rongga vokal), bukan isi ucapan.

Alur: frame → FFT → 40 filter mel (meniru kepekaan telinga non-linear) → logaritma → DCT → 13 koefisien.

Dua kolom per koefisien:

| Kolom | Definisi |
|---|---|
| `mfcc_mean_i` | rata-rata koefisien ke-`i` sepanjang frame bersuara → bentuk spektrum khas file |
| `mfcc_std_i` | simpangan baku koefisien ke-`i` → seberapa banyak bentuk spektrum berubah sepanjang ucapan |

Arti kasar tiap koefisien (pendekatan, bukan pemetaan eksak):

| Koefisien | Kira-kira mewakili |
|---|---|
| c0 | level keseluruhan (≈ log energi) |
| c1 | kemiringan spektrum (terang/gelap) |
| c2–c4 | bentuk kasar envelope → berkaitan dengan **formant F1–F3** |
| c5–c12 | detail halus / tekstur spektral |

Contoh nilai: `mfcc_mean_0` netral −370,4 vs marah −258,9 (konsisten dengan `rms_mean_db`); `mfcc_mean_1` netral +17,6 vs marah −0,86 (kemiringan spektrum).

### E. VAD — 1 kolom

| Kolom | Definisi | Median per kelas |
|---|---|---|
| `voiced_ratio` | proporsi frame yang ditandai bersuara oleh VAD | 0,44 / 0,45 / 0,46 / 0,45 |

### F. Bentuk sekuens untuk HMM

`output\features_frames.npz` — 672 array, satu per file, bentuk `(T, 13)`. Isi: MFCC 13 per frame (hanya frame bersuara), lalu **CMVN** per koefisien sepanjang waktu (mean 0, std 1). `T` berkisar 107–274 frame, median 165.

### G. Catatan pemakaian

| Butir | Keterangan |
|---|---|
| Fitur tidak berguna | `rms_std_db` (7,2–7,8 dB di semua kelas), `rms_range_db` (22,8–24,8), `voiced_ratio` (0,44–0,46) → kandidat dibuang, 36 → 33 fitur |
| Belum diekstrak | **formant F1–F3**, LPC, MFCC Δ/ΔΔ, jitter/shimmer, HNR |
| Formant vs MFCC | formant interpretable dan dipakai paper acuan; MFCC lebih stabil dan standar. Formant perlu ditambahkan untuk replikasi setara dengan paper |

**Keputusan: memakai MFCC, bukan formant.** Formant adalah puncak dari bentuk spektrum, sedangkan MFCC merangkum seluruh bentuk spektrum itu lewat 40 filter mel + DCT. Informasi formant dengan demikian sudah termuat secara tersirat di koefisien MFCC (khususnya c2–c4, lihat bagian D), hanya tidak dipisahkan sebagai F1–F3. Memisahkannya dengan tracker formant menambah parameter dan sumber error, tanpa serta-merta menambah informasi baru. MFCC dipilih karena lebih stabil, merupakan representasi standar, dan langsung dipakai di dua jalur: vektor utterance mean+std untuk baseline serta sekuens frame ber-CMVN untuk HMM. Ekstraksi F1–F3 tetap diperlukan jika tujuannya replikasi setara dengan paper acuan atau ablasi fitur.
