"""Flowchart proyek (PNG) dengan notasi standar: start/end, proses, keputusan.

Semua panah ortogonal: masuk dan keluar kotak tegak lurus sisi, sudut
membulat, dan tidak ada garis yang menembus label.
Output: flowchart.png di root proyek.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (Ellipse, FancyBboxPatch, Patch, PathPatch,
                                Polygon)
from matplotlib.path import Path

PROC = dict(fc="#DCE9F7", ec="#2F5D8A")
DEC = dict(fc="#FFF2CC", ec="#B8860B")
IO = dict(fc="#E2EFDA", ec="#4E7A3A")
TERM = dict(fc="#1F3864", ec="#1F3864")

ARROW = "#444444"
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT, "flowchart.png")


def process(ax, x, y, w, h, text, style=PROC, fs=10):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.7",
        linewidth=1.6, fc=style["fc"], ec=style["ec"], zorder=2))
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


def poly(ax, pts, head=True, r=1.4, label=None, lpos=None):
    """Garis ortogonal dengan sudut membulat dan panah di ujung akhir."""
    pts = [np.array(p, dtype=float) for p in pts]
    verts, codes = [tuple(pts[0])], [Path.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        v1, v2 = p0 - p1, p2 - p1
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        rr = min(r, n1 / 2, n2 / 2)
        verts.append(tuple(p1 + v1 / n1 * rr))
        codes.append(Path.LINETO)
        verts.append(tuple(p1))
        codes.append(Path.CURVE3)
        verts.append(tuple(p1 + v2 / n2 * rr))
        codes.append(Path.CURVE3)
    verts.append(tuple(pts[-1]))
    codes.append(Path.LINETO)

    ax.add_patch(PathPatch(Path(verts, codes), fill=False, lw=1.5,
                           ec=ARROW, zorder=1, capstyle="butt"))
    if head:
        ax.annotate("", xy=tuple(pts[-1]), xytext=tuple(pts[-2]),
                    arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.5,
                                    shrinkA=0, shrinkB=0, mutation_scale=15))
    if label:
        lx, ly = lpos
        ax.text(lx, ly, label, fontsize=9, color="#B03A2E",
                fontweight="bold", ha="center", va="center", zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.5))


def main():
    fig, ax = plt.subplots(figsize=(11, 15), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 102)
    ax.axis("off")

    ax.text(50, 101, "Klasifikasi Emosi Suara "
                     "(RAVDESS, 4 kelas)",
            ha="center", va="top", fontsize=15.5, fontweight="bold",
            color="#1F3864")

    # --- kotak ------------------------------------------------------------
    terminator(ax, 50, 96.2, 20, 5.2, "START")
    process(ax, 50, 87.5, 46, 6.2, "Input: Audio_Speech_Actors_01-24.zip")
    decision(ax, 50, 76.8, 34, 9.6, "Dataset lengkap?\n1.440 WAV · 48 kHz")
    process(ax, 50, 65.4, 46, 6.8, "Bangun tabel metadata\n672 baris × 19 kolom")
    decision(ax, 50, 54.4, 32, 9.2, "Ada duplikat /\nfile rusak?")
    process(ax, 50, 42.8, 48, 6.8, "Ekstraksi fitur\nF0 relatif · energi · MFCC 13")
    decision(ax, 50, 30.8, 30, 9.0, "Model mana?")

    process(ax, 17, 19.4, 28, 7.2, "Baseline statis\nSVM-RBF / RF", fs=9)
    process(ax, 50, 19.4, 28, 7.2, "Pembanding selevel\nGMM per kelas", fs=9)
    process(ax, 83, 19.4, 28, 7.2, "Metode utama\nHMM per kelas", fs=9)

    process(ax, 50, 9.2, 50, 6.4,
            "Evaluasi GroupKFold per aktor\nakurasi · macro-F1 · confusion matrix")
    terminator(ax, 50, 2.3, 20, 4.4, "END")

    # --- kotak samping ----------------------------------------------------
    process(ax, 86, 76.8, 24, 6.8, "Unduh dari Zenodo\n+ ekstrak", IO, fs=9.5)
    process(ax, 86, 54.4, 24, 6.2, "Tandai / buang\nduplikat", IO, fs=9.5)

    # --- alur utama -------------------------------------------------------
    poly(ax, [(50, 93.6), (50, 90.6)])                       # START -> Input
    poly(ax, [(50, 84.4), (50, 81.6)])                       # Input -> D1
    poly(ax, [(50, 72.0), (50, 68.8)], label="Tidak", lpos=(52.7, 70.4))
    poly(ax, [(50, 62.0), (50, 59.0)])                       # Metadata -> D2
    poly(ax, [(50, 49.8), (50, 46.2)], label="Tidak", lpos=(52.7, 48.0))
    poly(ax, [(50, 39.4), (50, 35.3)])                       # Ekstraksi -> D3

    # --- cabang unduh -----------------------------------------------------
    poly(ax, [(67, 76.8), (74, 76.8)], label="Ya", lpos=(70.5, 78.3))
    poly(ax, [(86, 80.2), (86, 87.5), (73, 87.5)],
         label="ulangi", lpos=(79.5, 88.9))

    # --- cabang duplikat --------------------------------------------------
    poly(ax, [(66, 54.4), (74, 54.4)], label="Ya", lpos=(70.0, 55.9))
    poly(ax, [(86, 51.3), (86, 48.4), (64, 48.4), (64, 46.2)])

    # --- cabang model -----------------------------------------------------
    poly(ax, [(35, 30.8), (17, 30.8), (17, 23.0)])
    poly(ax, [(50, 26.3), (50, 23.0)])
    poly(ax, [(65, 30.8), (83, 30.8), (83, 23.0)])

    # --- konvergensi ke evaluasi ------------------------------------------
    poly(ax, [(17, 15.8), (17, 13.7), (83, 13.7), (83, 15.8)], head=False)
    poly(ax, [(50, 15.8), (50, 12.4)])
    poly(ax, [(50, 6.0), (50, 4.5)])

    handles = [
        Patch(fc=TERM["fc"], ec=TERM["ec"], label="Terminator"),
        Patch(fc=PROC["fc"], ec=PROC["ec"], label="Proses"),
        Patch(fc=DEC["fc"], ec=DEC["ec"], label="Keputusan"),
        Patch(fc=IO["fc"], ec=IO["ec"], label="Input / tindakan data"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0),
              frameon=False, fontsize=9, ncol=4, handlelength=1.5)

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("gambar ditulis:", OUT)


if __name__ == "__main__":
    main()
