"""Gambar flowchart proyek (PNG) dengan matplotlib.

Output: flowchart.png di root proyek.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

DONE = dict(fc="#DCE9F7", ec="#2F5D8A")
SCRIPT = dict(fc="#FFF2CC", ec="#B8860B")
PENDING = dict(fc="#EDEDED", ec="#999999", ls="--")
EVAL = dict(fc="#E2EFDA", ec="#4E7A3A")

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, "flowchart.png")


def box(ax, x, y, w, h, text, style, fs=10.5, bold_first=False):
    p = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.4,rounding_size=1.2",
        linewidth=1.6, fc=style["fc"], ec=style["ec"],
        ls=style.get("ls", "-"), zorder=2,
    )
    ax.add_patch(p)
    if bold_first:
        lines = text.split("\n")
        ax.text(x, y + h / 2 - 1.6, lines[0], ha="center", va="top",
                fontsize=fs, fontweight="bold", zorder=3)
        if len(lines) > 1:
            ax.text(x, y + h / 2 - 4.2, "\n".join(lines[1:]), ha="center", va="top",
                    fontsize=fs - 1.2, color="#333333", zorder=3)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3)


def arrow(ax, p1, p2, style="angle,angleA=0,angleB=90,rad=4"):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=16, linewidth=1.5,
        color="#444444", connectionstyle=style, zorder=1,
        shrinkA=2, shrinkB=2,
    ))


def main():
    fig, ax = plt.subplots(figsize=(11.5, 14.5), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 99, "Alur Proyek — Klasifikasi Emosi Suara", ha="center", va="top",
            fontsize=17, fontweight="bold", color="#1F3864")
    ax.text(50, 95.6, "RAVDESS · 4 kelas: netral, senang, sedih, marah", ha="center",
            va="top", fontsize=11.5, color="#555555")

    # spine
    box(ax, 50, 88, 56, 7.5,
        "Sumber data: Zenodo v1.0.0\nAudio_Speech_Actors_01-24.zip (208 MB)", DONE, bold_first=True)
    box(ax, 50, 78, 56, 7.5,
        "data/raw/ravdess/\n1.440 WAV · 48 kHz · 16-bit · mono", DONE, bold_first=True)
    box(ax, 50, 68, 56, 7.5,
        "build_metadata.py\nparse nama file + header WAV", SCRIPT, bold_first=True)
    box(ax, 50, 58, 56, 7.5,
        "metadata_ravdess.csv\n672 baris × 19 kolom", DONE, bold_first=True)
    box(ax, 50, 46.5, 56, 9.5,
        "extract_features.py\nresample 16 kHz · pre-emphasis · Hamming · MFCC 13\nYIN F0 60–400 Hz · VAD · CMVN",
        SCRIPT, bold_first=True)

    # branches
    box(ax, 25.5, 32, 42, 8.5,
        "features_utterance.csv\n672 × 42 — vektor per file", DONE, bold_first=True, fs=10)
    box(ax, 74.5, 32, 42, 8.5,
        "features_frames.npz\n672 sekuens T × 13 — per frame", DONE, bold_first=True, fs=10)

    box(ax, 25.5, 19.5, 42, 8.5,
        "Baseline (pembanding)\nSVM-RBF · RandomForest\nacc 0,671 / 0,635", EVAL, bold_first=True, fs=10)
    box(ax, 74.5, 19.5, 42, 8.5,
        "Metode utama (HMM)\nGaussianHMM per kelas\nBaum–Welch", PENDING, bold_first=True, fs=10)

    box(ax, 50, 9.5, 56, 6.5,
        "Evaluasi — GroupKFold 5-fold per aktor\nakurasi · macro-F1 · confusion matrix", EVAL, bold_first=True)

    # arrows
    for y1, y2 in [(84.2, 81.8), (74.2, 71.8), (64.2, 61.8), (54.2, 51.3)]:
        arrow(ax, (50, y1), (50, y2), "arc3,rad=0")

    arrow(ax, (50, 41.7), (25.5, 36.3))
    arrow(ax, (50, 41.7), (74.5, 36.3))
    arrow(ax, (25.5, 27.7), (25.5, 23.8), "arc3,rad=0")
    arrow(ax, (74.5, 27.7), (74.5, 23.8), "arc3,rad=0")
    arrow(ax, (25.5, 15.0), (46, 13.0))
    arrow(ax, (74.5, 15.0), (54, 13.0))

    # legend
    handles = [
        Patch(fc=DONE["fc"], ec=DONE["ec"], label="Selesai"),
        Patch(fc=SCRIPT["fc"], ec=SCRIPT["ec"], label="Skrip"),
        Patch(fc=PENDING["fc"], ec=PENDING["ec"], ls="--", label="Belum dijalankan"),
        Patch(fc=EVAL["fc"], ec=EVAL["ec"], label="Evaluasi"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.005),
              frameon=False, fontsize=9.5, ncol=4, handlelength=1.6)

    ax.text(50, 4.6, "Split selalu per aktor · WAV tidak dinormalisasi · energi di-centering per aktor",
            ha="center", fontsize=9, color="#666666", style="italic")

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("gambar ditulis:", OUT)


if __name__ == "__main__":
    main()
