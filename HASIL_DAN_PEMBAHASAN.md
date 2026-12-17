# Sintesis Hasil dan Keterbatasan

## Hasil evaluasi

Evaluasi menggunakan prediksi out-of-fold pada 671 rekaman RAVDESS setelah satu duplikat identik dikeluarkan. Pembagian dilakukan dengan GroupKFold lima fold berdasarkan aktor, sehingga rekaman seorang aktor hanya muncul di data latih atau data uji pada tiap fold. Metrik utama adalah macro-F1 karena dukungan kelas netral lebih kecil.

| Model | Representasi | Akurasi | Macro-F1 |
|---|---|---:|---:|
| SVM-RBF | 6 fitur pitch dan energi | **0,566** | **0,563** |
| Random Forest | 6 fitur pitch dan energi | 0,544 | 0,532 |
| GMM | MFCC 13 dimensi per frame | 0,519 | 0,514 |
| HMM left-to-right | MFCC 13 dimensi per frame | 0,411 | 0,384 |

Pada baseline prosodik, SVM-RBF memperoleh macro-F1 tertinggi. GMM mengungguli HMM sebesar **0,130 macro-F1** ketika keduanya memakai sekuens MFCC per frame yang sama. Hasil ini menunjukkan bahwa HMM pada konfigurasi yang diuji belum memanfaatkan urutan temporal secara efektif. Hasil tersebut tidak membuktikan bahwa HMM secara umum lebih buruk daripada GMM karena jumlah state, inisialisasi, dan bentuk transisi yang diuji masih terbatas.

Perbandingan lintas semua model perlu dibaca dengan hati-hati: SVM dan Random Forest memakai enam fitur pitch/energi, sedangkan GMM dan HMM memakai MFCC per frame. Karena masukan model berbeda, skor SVM yang lebih tinggi tidak dapat diatribusikan hanya pada jenis classifier. Perbandingan GMM dengan HMM lebih sebanding karena keduanya menggunakan representasi dan split yang sama.

Kinerja per kelas menunjukkan bahwa kelas marah paling konsisten dikenali oleh semua model selain HMM: F1 kelas marah sekitar **0,640–0,650** untuk SVM, RF, dan GMM. SVM memperoleh F1 tertinggi untuk netral (**0,543**) dan senang (**0,562**), sementara RF memperoleh F1 tertinggi untuk sedih (**0,543**). HMM menghasilkan F1 terendah pada netral (**0,217**).

Kesalahan dominan berbeda antar model. SVM paling sering memprediksi rekaman sedih sebagai netral (**75 dari 192**); RF paling sering menukar senang menjadi marah (**50 dari 191**). Pada GMM, kesalahan terbesar adalah sedih menjadi netral (**46 dari 192**), sedangkan pada HMM adalah senang menjadi sedih (**64 dari 191**). Pola ini menunjukkan tumpang tindih sinyal antar emosi, bukan satu pasangan kelas yang selalu tertukar pada semua pendekatan.

Macro-F1 antar fold juga berubah: SVM **0,478–0,606**, RF **0,460–0,575**, GMM **0,412–0,599**, dan HMM **0,326–0,463**. Variasi ini menunjukkan hasil sensitif terhadap aktor yang menjadi kelompok uji. Angka gabungan lima fold sebaiknya disertai rentang tersebut; interval kepercayaan belum dihitung.

## Diagnostik HMM

Jumlah state dipilih di antara 3 dan 5 menggunakan GroupKFold dua fold di bagian data latih. Lima state terpilih pada seluruh outer fold. Batas Baum–Welch dinaikkan menjadi 100 iterasi. Dari 20 model outer-fold (empat kelas pada lima fold), **19 memenuhi toleransi perubahan log-likelihood 0,01**, sementara satu model kelas marah pada fold kelima mencapai batas 100 iterasi tanpa memenuhi toleransi. Karena itu skor HMM tetap perlu dianggap sementara, walaupun masalah batas iterasi hanya tersisa pada satu fit.

## Ablasi tahap PSD

Bagian ini menguji apakah tahap pengolahan sinyal ikut menentukan hasil, atau hanya konvensi sebelum classifier. Semua representasi dibangun dari mel-spectrogram yang sama, dengan frame, hop, Hamming window, dan VAD yang identik. Yang berubah hanya tahap terakhir rantai: apakah DCT dipakai, dan berapa koefisien yang diambil.

Konfigurasi model pada ablasi ini mengikuti setelan HMM 4 state dengan transisi bebas dan GMM 8 komponen. Karena itu baris `mfcc13` di bawah adalah acuan **di dalam eksperimen ini**, bukan angka pada tabel hasil di atas yang memakai HMM left-to-right 5 state.

| Representasi | Dimensi | Normalisasi | Akurasi GMM | Macro-F1 GMM | Akurasi HMM | Macro-F1 HMM |
|---|---:|---|---:|---:|---:|---:|
| log-Mel 40, tanpa DCT | 40 | CMVN | 0,502 | 0,494 | 0,484 | 0,482 |
| log-Mel 40, tanpa CMVN | 40 | tidak ada | 0,560 | 0,555 | 0,525 | 0,511 |
| DCT penuh | 40 | CMVN | 0,417 | 0,407 | 0,393 | 0,382 |
| MFCC 13 (acuan) | 13 | CMVN | **0,571** | **0,561** | **0,528** | **0,521** |

Tiga hal yang terbaca:

- **DCT penuh tanpa pemotongan merugikan.** Pada dimensi dan normalisasi yang sama, log-Mel (0,494) mengungguli DCT (0,407) untuk GMM, dan 0,482 lawan 0,382 untuk HMM. DCT 40 bersifat ortogonal dan bisa dibalik, jadi informasinya tidak hilang. Yang berubah adalah penyebaran energi ke koefisien orde tinggi yang variansnya kecil. Setelah CMVN menyeragamkan varians tiap koefisien, koefisien orde tinggi itu ikut masuk ke perhitungan likelihood sebagai derau.
- **Pemotongan ke 13 koefisien yang menyelamatkan DCT.** Dari DCT 40 ke MFCC 13, GMM naik 0,407 ke 0,561 dan HMM 0,382 ke 0,521. DCT berperan sebagai dekorelasi, lalu 13 koefisien pertama menyimpan amplop spektral dan membuang sisanya.
- **CMVN tidak netral untuk log-Mel.** log-Mel dengan CMVN 0,494, tanpa CMVN 0,555. Pada pita mel sempit di frekuensi tinggi simpangan bakunya kecil, sehingga pembagian oleh std memperkuat derau. Pada MFCC efek ini tidak muncul karena koefisien orde tinggi sudah dibuang lebih dulu.

Rentang macro-F1 antar konfigurasi mencapai 0,15 untuk GMM dan 0,14 untuk HMM, lebih besar daripada selisih antar model pada konfigurasi yang sama. Artinya pemilihan representasi bukan detail administratif, dan pipeline MFCC 13 dengan CMVN yang dipakai sekarang adalah konfigurasi terbaik dari empat yang diuji. Batasnya: satu skema pembagian lima fold per aktor, tanpa interval kepercayaan.

`log-Mel 40 tanpa CMVN` adalah kontrol, bukan pembanding langsung DCT 40, karena normalisasinya berbeda. Pembanding DCT yang sah adalah log-Mel 40 dengan CMVN lawan DCT 40 dengan CMVN, keduanya 40 dimensi.

Proses dan keluaran ablasi: `notebooks/ablation_tahap_psd.ipynb`, `scripts/ablation_psd_stage.py`, dan `output/psd_stage_results.csv`.

## Keterbatasan dan ruang lingkup kesimpulan

- Dataset berisi **671 rekaman dari 24 aktor** setelah satu duplikat dibuang; jumlah kelas tidak seimbang: netral **96**, senang **191**, sedih **192**, dan marah **192**. Macro-F1 digunakan untuk mengurangi dominasi kelas yang lebih besar, tetapi hasil tetap khusus untuk sampel ini.
- Dataset RAVDESS berisi emosi akting dalam bahasa Inggris dan dua kalimat tetap. Hasil tidak langsung mewakili emosi spontan, penutur bahasa Indonesia, kalimat bebas, atau kondisi perekaman sehari-hari.
- Intensitas terkait dengan label emosi dalam dataset: netral hanya memiliki rekaman berintensitas normal, sementara kelas lain mencakup intensitas normal dan kuat. Karena itu sebagian perbedaan yang dipelajari model dapat terkait dengan intensitas.
- GroupKFold menjaga aktor uji terpisah dari aktor latih, tetapi hanya lima pembagian dievaluasi dan ukuran fold berbeda. Variasi antar fold dilaporkan; ketidakpastian belum diestimasi dengan interval kepercayaan atau pengulangan split.
- SVM/RF dan GMM/HMM menerima representasi fitur yang berbeda. Hasilnya berguna untuk membandingkan jalur fitur/model yang diuji, tetapi bukan eksperimen yang mengisolasi efek classifier secara sempurna.
- HMM menggunakan left-to-right dengan transisi awal tetap, lima state terpilih, dan emisi Gaussian diagonal. Satu fit belum mencapai toleransi pada batas iterasi; desain dan inisialisasi alternatif belum diuji.
- Audit split SVM satu seed menghasilkan macro-F1 **0,577** pada split acak dan **0,563** pada split aktor; semua fold acak memiliki aktor yang sama di train/test. Selisih kecil ini menunjukkan potensi optimisme, tetapi satu seed dan satu classifier tidak cukup untuk mengukur efek memorisasi secara kuat.
- Pemeriksaan MFCC-DTW mencakup **912 pasangan** dalam subset audio. Satu pasangan identik sebelumnya diketahui; lima pasangan non-identik teratas memiliki korelasi waveform maksimum **0,156–0,327**, dibanding **1,000** pada duplikat identik. Tidak ada pasangan tambahan yang dikonfirmasi sebagai near-duplicate; threshold DTW belum divalidasi dan kandidat perlu didengar bila keputusan eksklusi dibutuhkan.
- Uji lintas bahasa belum dilakukan karena korpus emosi Indonesia belum tersedia.

## Kesimpulan

Pada eksperimen ini, SVM-RBF berbasis pitch dan energi memberi macro-F1 tertinggi (**0,563**), disusul RF (**0,532**). Untuk representasi sekuens MFCC yang sama, GMM (**0,514**) mengungguli HMM (**0,384**). Temuan tersebut terbatas pada RAVDESS dan konfigurasi yang diuji. Sebelum menyimpulkan manfaat HMM, fit yang belum konvergen perlu dituntaskan dan rancangan HMM perlu ditinjau. Evaluasi lintas bahasa atau pada ujaran spontan memerlukan data tambahan.

## Artefak pendukung

Proses dan output yang dapat direproduksi tersimpan di `notebooks/evaluasi_model.ipynb`. Metrik, confusion matrix, prediksi per rekaman, metrik per kelas/fold, dan diagnostik konvergensi tersedia di `output/model_evaluation/`.


## Pemeriksaan validasi tambahan

Satu fit HMM kelas marah pada fold kelima diulang dengan batas 300 iterasi. Model memenuhi toleransi pada iterasi **107**; prediksi fold kelima dan macro-F1 keseluruhan tidak berubah. Audit split acak SVM menunjukkan kenaikan macro-F1 **0,014** dan actor overlap **24** pada setiap fold random. Audit kemiripan memeringkat 912 pasangan MFCC-DTW; hanya duplikat identik yang terkonfirmasi, sementara kandidat non-identik teratas belum memenuhi bukti waveform kuat. Rincian kode dan tabel tersimpan di `notebooks/audit_validasi.ipynb` dan `output/model_evaluation/`.
