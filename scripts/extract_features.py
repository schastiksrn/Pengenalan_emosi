"""Ekstraksi fitur RAVDESS (subset 4 kelas): prosodik + spektral.

Input : data/processed/metadata_ravdess.csv
Output: output/features_utterance.csv      (1 baris = 1 file, untuk SVM/RF)
        output/features_frames.npz         (deret frame per file, untuk HMM)

Fitur:
- F0 (YIN) hanya pada frame bersuara (VAD), dinyatakan absolut dan relatif
  terhadap baseline per aktor dalam semiton.
- Energi RMS dari sinyal asli (sebelum pre-emphasis), plus versi ter-centering
  per aktor.
- MFCC 13 dari sinyal pre-emphasis + Hamming. Untuk vektor utterance dipakai
  mean/std; untuk HMM dipakai deret frame dengan CMVN per file.
"""

import os

import librosa
import numpy as np
import pandas as pd

SR = 16000
FRAME = 400          # 25 ms
HOP = 160            # 10 ms
N_FFT = 512
N_MELS = 40
N_MFCC = 13
F0_MIN, F0_MAX = 60, 400
PREEMPH = 0.97

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PROJECT, "data", "raw", "ravdess")
META = os.path.join(PROJECT, "data", "processed", "metadata_ravdess.csv")
OUT_DIR = os.path.join(PROJECT, "output")


def frame_stats(values):
    if values.size == 0:
        return np.nan, np.nan, np.nan
    p05, p95 = np.percentile(values, [5, 95])
    return float(np.mean(values)), float(np.std(values)), float(p95 - p05)


def process(path):
    y, _ = librosa.load(path, sr=SR, mono=True)          # downmix + resample
    y_pre = librosa.effects.preemphasis(y, coef=PREEMPH)

    # VAD: interval bersuara -> mask per frame
    intervals = librosa.effects.split(y, top_db=30, frame_length=FRAME, hop_length=HOP)
    n_frames = 1 + len(y) // HOP
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in intervals:
        mask[start // HOP:min(end // HOP + 1, n_frames)] = True

    # F0 pada sinyal asli (pre-emphasis merusak estimasi periode)
    f0 = librosa.yin(y, fmin=F0_MIN, fmax=F0_MAX, sr=SR,
                     frame_length=1024, hop_length=HOP)
    f0 = f0[:n_frames]
    f0v = f0[mask[:len(f0)]]

    # Energi pada sinyal asli
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0][:n_frames]
    db = 20 * np.log10(rms + 1e-10)
    dbv = db[mask[:len(db)]]

    # MFCC pada sinyal pre-emphasis
    mel = librosa.feature.melspectrogram(y=y_pre, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                         win_length=FRAME, n_mels=N_MELS,
                                         fmin=20, fmax=SR / 2 - 400, window="hamming")
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    mfcc = mfcc[:, :n_frames]
    mfcc_v = mfcc[:, mask[:mfcc.shape[1]]]

    f0_mean, f0_std, f0_range = frame_stats(f0v)
    e_mean, e_std, e_range = frame_stats(dbv)

    row = {
        "f0_median_hz": float(np.median(f0v)) if f0v.size else np.nan,
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
        "f0_range_hz": f0_range,
        "voiced_ratio": float(mask.mean()),
        "rms_mean_db": e_mean,
        "rms_std_db": e_std,
        "rms_range_db": e_range,
    }
    for i in range(N_MFCC):
        row[f"mfcc_mean_{i}"] = float(np.mean(mfcc_v[i])) if mfcc_v.shape[1] else np.nan
        row[f"mfcc_std_{i}"] = float(np.std(mfcc_v[i])) if mfcc_v.shape[1] else np.nan

    # deret frame untuk HMM: CMVN per koefisien sepanjang waktu
    seq = mfcc_v.T.astype(np.float32)
    if seq.shape[0] > 1:
        seq = (seq - seq.mean(axis=0)) / (seq.std(axis=0) + 1e-8)

    return row, seq


def main():
    meta = pd.read_csv(META)
    rows, frames = [], {}

    for i, r in meta.iterrows():
        path = os.path.join(RAW, r["file"])
        row, seq = process(path)
        row.update({k: r[k] for k in ["file", "actor_id", "gender", "emotion",
                                      "intensity", "is_duplicate"]})
        rows.append(row)
        frames[os.path.basename(r["file"])[:-4]] = seq
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(meta)} file", flush=True)

    df = pd.DataFrame(rows)

    # F0 relatif: semiton terhadap baseline (median) aktor
    base = df.groupby("actor_id")["f0_median_hz"].median()
    df["f0_rel_semitone"] = 12 * np.log2(df["f0_median_hz"] / df["actor_id"].map(base))

    # Energi ter-centering per aktor
    ebase = df.groupby("actor_id")["rms_mean_db"].median()
    df["rms_mean_actor_centered"] = df["rms_mean_db"] - df["actor_id"].map(ebase)

    cols = ["file", "actor_id", "gender", "emotion", "intensity", "is_duplicate",
            "f0_median_hz", "f0_mean_hz", "f0_std_hz", "f0_range_hz", "f0_rel_semitone",
            "voiced_ratio", "rms_mean_db", "rms_std_db", "rms_range_db",
            "rms_mean_actor_centered"] + \
           [f"mfcc_mean_{i}" for i in range(N_MFCC)] + \
           [f"mfcc_std_{i}" for i in range(N_MFCC)]
    df = df[cols].round(4)

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "features_utterance.csv"), index=False,
              encoding="utf-8-sig")
    np.savez_compressed(os.path.join(OUT_DIR, "features_frames.npz"), **frames)

    print(f"utterance: {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"frames   : {len(frames)} sekuens, total {sum(v.shape[0] for v in frames.values())} frame")
    print(df.groupby("emotion")[["f0_rel_semitone", "rms_mean_actor_centered"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
