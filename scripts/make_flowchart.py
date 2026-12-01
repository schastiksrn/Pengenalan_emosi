"""Flowchart proyek (PNG) dengan notasi standar: start/end, proses, keputusan.

Output: flowchart.png di root proyek.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon

PROC = dict(fc="#DCE9F7", ec="#2F5D8A")
DEC = dict(fc="#FFF2CC", ec="#B8860B")
IO = dict(fc="#E2EFDA", ec="#4E7A3A")
PEND = dict(fc="#EDEDED", ec="#999999", ls="--")
TERM = dict(fc="#1F3864", ec="#1F3864")

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, "flowchart.png")


def process(ax, x, y, w, h, text, style=PROC, fs=10):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.4,rounding_size=0.8",
        linewidth=1.6, fc=style["fc"], ec=style["ec"],
        ls=style.get("ls", "-"), zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3)


def decision(ax, x, y, w, h, text, fs=9.8):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(pts, closed=True, fc=DEC["fc"], ec=DEC["ec"],
                         linewidth=1.6, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3)


def terminator(ax, x, y, w, h, text, fs=11):
    ax.add_patch(Ellipse((x, y), w, h, fc=TERM["fc"], ec=TERM["ec"], zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            color="white", fontweight="bold", zorder=3)


def arrow(ax, p1, p2, style="arc3,rad=0", label=None, lpos=None):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=15, linewidth=1.5,
        color="#444444", connectionstyle=style, zorder=1,
        shrinkA=1, shrinkB=1))
    if label:
        lx, ly = lpos if lpos else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        ax.text(lx, ly, label, fontsize=9, color="#B03A2E", fontweight="bold",
                ha="center", va="center", zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.2))


def main():
    fig, ax = plt.subplots(figsize=(11, 15), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(-2, 102)
    ax.axis("off")

    ax.text(50, 101, "Flowchart Proyek — Klasifikasi Emosi Suara (RAVDESS, 4 kelas)",
            ha="center", va="top", fontsize=15.5, fontweight="bold", color="#1F3864")

    terminator(ax, 50, 96, 20, 5, "START")
    process(ax, 50, 88, 46, 6, "Input: Audio_Speech_Actors_01-24.zip (208 MB)")
    decision(ax, 50, 77, 34, 11, "Dataset lengkap?\n1.440 WAV · 48 kHz")
    process(ax, 50, 65.5, 46, 6.5, "Bangun tabel metadata\n672 baris × 19 kolom")
    decision(ax, 50, 54.5, 32, 10, "Ada duplikat /\nfile rusak?")
    process(ax, 50, 43, 48, 6.5, "Ekstraksi fitur\nF0 relatif · energi · MFCC 13")
    decision(ax, 50, 31.5, 30, 10, "Model mana?")
    process(ax, 25, 20, 34, 7, "Latih baseline\n SVM-RBF dan RandomForest", PEND)
    process(ax, 75, 20, 34, 7, "Latih HMM per kelas\nGaussianHMM", PEND)
    process(ax, 50, 10, 50, 6.5, "Evaluasi GroupKFold per aktor\nakurasi · macro-F1 · confusion matrix")
    terminator(ax, 50, 2.5, 20, 5, "END")

    # sisi kanan: unduh dataset
    process(ax, 85, 77, 24, 6.5, "Unduh dari Zenodo\n+ ekstrak", IO, fs=9.5)
    # sisi kanan: tangani duplikat
    process(ax, 85, 54.5, 24, 6, "Tandai / buang\nduplikat", IO, fs=9.5)

    # alur utama
    arrow(ax, (50, 93.5), (50, 91.2))
    arrow(ax, (50, 85), (50, 82.7))
    arrow(ax, (50, 71.5), (50, 69.0), label="Ya", lpos=(53, 70.2))
    arrow(ax, (50, 62.2), (50, 59.7))
    arrow(ax, (50, 49.5), (50, 46.5), label="Tidak", lpos=(54.5, 48))
    arrow(ax, (50, 39.7), (50, 36.7))

    # cabang unduh
    arrow(ax, (67, 77), (72.8, 77), label="Tidak", lpos=(69.9, 78.8))
    arrow(ax, (85, 80.4), (43, 80.4), "angle,angleA=90,angleB=180,rad=6",
          label="ulangi", lpos=(76, 81.6))

    # cabang duplikat
    arrow(ax, (66, 54.5), (72.8, 54.5), label="Ya", lpos=(69.4, 56.2))
    arrow(ax, (85, 51.3), (57, 46.8), "angle,angleA=-90,angleB=180,rad=6")

    # cabang model
    arrow(ax, (35, 31.5), (25, 23.9), "angle,angleA=180,angleB=90,rad=5")
    arrow(ax, (65, 31.5), (75, 23.9), "angle,angleA=0,angleB=90,rad=5")
    ax.text(30.5, 33.4, "pembanding", fontsize=8.5, color="#555555", ha="center")
    ax.text(69.5, 33.4, "utama", fontsize=8.5, color="#555555", ha="center")

    # konvergensi ke evaluasi
    arrow(ax, (25, 16.5), (43, 13.5))
    arrow(ax, (75, 16.5), (57, 13.5))
    arrow(ax, (50, 6.7), (50, 5.1))

    handles = [
        Patch(fc=TERM["fc"], ec=TERM["ec"], label="Terminator"),
        Patch(fc=PROC["fc"], ec=PROC["ec"], label="Proses"),
        Patch(fc=DEC["fc"], ec=DEC["ec"], label="Keputusan"),
        Patch(fc=IO["fc"], ec=IO["ec"], label="Input / tindakan data"),
        Patch(fc=PEND["fc"], ec=PEND["ec"], ls="--", label="Belum dijalankan"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0),
              frameon=False, fontsize=9, ncol=5, handlelength=1.5)

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("gambar ditulis:", OUT)


if __name__ == "__main__":
    main()
