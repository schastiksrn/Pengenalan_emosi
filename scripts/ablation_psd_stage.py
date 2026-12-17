"""Ablasi tahap PSD: log-Mel vs DCT penuh vs MFCC-13.

Semua representasi dibangun dari mel-spectrogram yang sama, jadi satu-satunya
yang berubah adalah tahap terakhir rantai PSD (DCT dan pemotongannya).

Output:
  output/psd_stage_features.npz   cache tiga representasi per frame
  output/psd_stage_results.csv    metrik per konfigurasi
"""

import os
import time

import librosa
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold

SR = 16000
FRAME = 400
HOP = 160
N_FFT = 512
N_MELS = 40
N_MFCC = 13
PREEMPH = 0.97
LABELS = ["netral", "senang", "sedih", "marah"]

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PROJECT, "data", "raw", "ravdess")
META = os.path.join(PROJECT, "data", "processed", "metadata_ravdess.csv")
OUT_DIR = os.path.join(PROJECT, "output")
CACHE = os.path.join(OUT_DIR, "psd_stage_features.npz")


def cmvn(seq):
    if seq.shape[0] > 1:
        return (seq - seq.mean(axis=0)) / (seq.std(axis=0) + 1e-8)
    return seq


def build_cache():
    meta = pd.read_csv(META)
    out = {"logmel": {}, "dct": {}, "mfcc": {}, "keys": []}

    for i, r in meta.iterrows():
        path = os.path.join(RAW, r["file"])
        y, _ = librosa.load(path, sr=SR, mono=True)
        y_pre = librosa.effects.preemphasis(y, coef=PREEMPH)

        intervals = librosa.effects.split(y, top_db=30, frame_length=FRAME,
                                          hop_length=HOP)
        n_frames = 1 + len(y) // HOP
        mask = np.zeros(n_frames, dtype=bool)
        for start, end in intervals:
            mask[start // HOP:min(end // HOP + 1, n_frames)] = True

        mel = librosa.feature.melspectrogram(
            y=y_pre, sr=SR, n_fft=N_FFT, hop_length=HOP, win_length=FRAME,
            n_mels=N_MELS, fmin=20, fmax=SR / 2 - 400, window="hamming")
        logmel = librosa.power_to_db(mel)
        dct = librosa.feature.mfcc(S=logmel, n_mfcc=N_MELS)

        logmel = logmel[:, :n_frames]
        dct = dct[:, :n_frames]
        m = mask[:logmel.shape[1]]

        key = os.path.basename(r["file"])[:-4]
        out["logmel"][key] = logmel[:, m].T.astype(np.float32)
        out["dct"][key] = dct[:, m].T.astype(np.float32)
        out["mfcc"][key] = dct[:N_MFCC, m].T.astype(np.float32)
        out["keys"].append(key)

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(meta)} file", flush=True)

    arrays = {}
    for rep in ("logmel", "dct", "mfcc"):
        for k, v in out[rep].items():
            arrays[f"{rep}::{k}"] = v
    np.savez_compressed(CACHE, **arrays)
    print("cache ditulis:", CACHE)


def load_sequences(rep):
    data = np.load(CACHE)
    return {k.split("::", 1)[1]: data[k] for k in data.files
            if k.startswith(rep + "::")}


def evaluate(rep, norm, meta, y, groups, gkf, n_states=4, n_comp=8):
    seqs = load_sequences(rep)
    keys = [os.path.basename(f)[:-4] for f in meta["file"]]
    if norm == "cmvn":
        seqs = {k: cmvn(v) for k, v in seqs.items()}

    pred_gmm = np.empty(len(y), dtype=object)
    pred_hmm = np.empty(len(y), dtype=object)

    for fold, (tr, te) in enumerate(gkf.split(meta, y, groups), start=1):
        gmms, hmms = {}, {}
        for label in LABELS:
            train_keys = [keys[i] for i in tr if y[i] == label]
            train_seqs = [seqs[k] for k in train_keys if len(seqs[k]) >= n_states]
            X = np.concatenate(train_seqs, axis=0)
            lengths = [len(s) for s in train_seqs]

            gmm = GaussianMixture(n_components=n_comp, covariance_type="diag",
                                  reg_covar=1e-3, max_iter=200, n_init=2,
                                  random_state=42)
            gmm.fit(X)
            gmms[label] = gmm

            hmm = GaussianHMM(n_components=n_states, covariance_type="diag",
                              n_iter=100, min_covar=1e-3, random_state=42)
            hmm.fit(X, lengths)
            hmms[label] = hmm

        for i in te:
            s = seqs[keys[i]]
            gs = {lb: gmms[lb].score(s) for lb in LABELS}
            hs = {lb: hmms[lb].score(s) / max(len(s), 1) for lb in LABELS}
            pred_gmm[i] = max(gs, key=gs.get)
            pred_hmm[i] = max(hs, key=hs.get)
        print(f"    fold {fold}/5 selesai", flush=True)

    return pred_gmm, pred_hmm


def main():
    t0 = time.time()
    if not os.path.exists(CACHE):
        build_cache()
        print(f"ekstraksi {time.time() - t0:.0f} s")

    meta = pd.read_csv(META)
    meta = meta[meta["is_duplicate"] == 0].reset_index(drop=True)
    y = meta["emotion"].values
    groups = meta["actor_id"].values
    gkf = GroupKFold(n_splits=5)

    configs = [
        ("mfcc13", "mfcc", "cmvn"),
        ("dct40", "dct", "cmvn"),
        ("logmel40", "logmel", "cmvn"),
        ("logmel40_raw", "logmel", "none"),
    ]

    rows = []
    for name, rep, norm in configs:
        print(f"\n=== {name} ({rep}, norm={norm}) ===", flush=True)
        t = time.time()
        pg, ph = evaluate(rep, norm, meta, y, groups, gkf)
        for model, pred in (("GMM", pg), ("HMM", ph)):
            rows.append({
                "konfigurasi": name,
                "representasi": rep,
                "normalisasi": norm,
                "model": model,
                "akurasi": accuracy_score(y, pred),
                "balanced_acc": balanced_accuracy_score(y, pred),
                "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
                "detik": round(time.time() - t, 1),
            })
            print(f"  {model}: acc {rows[-1]['akurasi']:.4f} "
                  f"f1 {rows[-1]['f1_macro']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "psd_stage_results.csv"), index=False)
    print("\n" + df.round(4).to_string(index=False))
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
