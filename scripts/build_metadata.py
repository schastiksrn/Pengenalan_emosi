"""Bangun tabel metadata RAVDESS (subset 4 kelas) dari nama file + header WAV.

Output: metadata_ravdess.csv (672 baris, 1 baris = 1 file rekaman)
Tidak mengubah file audio apa pun.
"""

import csv
import glob
import hashlib
import os
import wave

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJECT, "data", "raw", "ravdess")
OUT = os.path.join(PROJECT, "data", "processed", "metadata_ravdess.csv")

EMOTION = {
    "01": "netral",
    "02": "tenang",
    "03": "senang",
    "04": "sedih",
    "05": "marah",
    "06": "takut",
    "07": "jijik",
    "08": "terkejut",
}
KEEP = {"01", "03", "04", "05"}
INTENSITY = {"01": "normal", "02": "kuat"}
STATEMENT = {"01": "kids are talking by the door", "02": "dogs are sitting by the door"}

FIELDS = [
    "file", "filename", "actor_id", "gender", "emotion_code", "emotion",
    "intensity_code", "intensity", "statement", "repetition",
    "sr", "n_channels", "duration_s", "peak", "rms_dbfs",
    "rms_dbfs_actor_centered", "clip_share", "md5", "is_duplicate",
]


def parse(name):
    parts = name[:-4].split("-")
    if len(parts) != 7:
        raise ValueError(f"nama file tidak valid: {name}")
    return {
        "modality": parts[0],
        "channel": parts[1],
        "emotion_code": parts[2],
        "intensity_code": parts[3],
        "statement": parts[4],
        "repetition": parts[5],
        "actor_id": int(parts[6]),
    }


def read_audio(path):
    with wave.open(path) as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if ch == 2:
        x = x.reshape(-1, 2).mean(axis=1)
    return sr, ch, n / sr, x


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "Actor_*", "*.wav")))
    rows = []

    for path in files:
        meta = parse(os.path.basename(path))
        if meta["emotion_code"] not in KEEP:
            continue
        sr, ch, dur, x = read_audio(path)
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
        rows.append({
            "file": os.path.relpath(path, ROOT).replace("\\", "/"),
            "filename": os.path.basename(path),
            "actor_id": meta["actor_id"],
            "gender": "pria" if meta["actor_id"] % 2 == 1 else "wanita",
            "emotion_code": meta["emotion_code"],
            "emotion": EMOTION[meta["emotion_code"]],
            "intensity_code": meta["intensity_code"],
            "intensity": INTENSITY[meta["intensity_code"]],
            "statement": STATEMENT[meta["statement"]],
            "repetition": int(meta["repetition"]),
            "sr": sr,
            "n_channels": ch,
            "duration_s": round(dur, 4),
            "peak": round(peak, 6),
            "rms_dbfs": round(20 * np.log10(rms + 1e-12), 2),
            "clip_share": round(float(np.mean(np.abs(x) >= 0.99)), 6) if x.size else 0.0,
            "md5": hashlib.md5(open(path, "rb").read()).hexdigest(),
        })

    # centering energi per aktor: buang baseline gain tiap pembicara
    by_actor = {}
    for r in rows:
        by_actor.setdefault(r["actor_id"], []).append(r["rms_dbfs"])
    for r in rows:
        r["rms_dbfs_actor_centered"] = round(r["rms_dbfs"] - float(np.median(by_actor[r["actor_id"]])), 2)

    # tandai duplikat identik (MD5 sama), simpan yang nama file-nya paling kecil
    seen = {}
    for r in sorted(rows, key=lambda z: z["filename"]):
        r["is_duplicate"] = 0
        if r["md5"] in seen:
            r["is_duplicate"] = 1
        else:
            seen[r["md5"]] = r["filename"]

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"tabel ditulis: {OUT}")
    print(f"baris: {len(rows)} | kolom: {len(FIELDS)} | duplikat ditandai: {sum(r['is_duplicate'] for r in rows)}")


if __name__ == "__main__":
    main()
