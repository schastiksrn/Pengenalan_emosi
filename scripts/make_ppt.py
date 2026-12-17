"""Bangun deck presentasi proyek emosi suara (RAVDESS, MFCC + HMM).

Jalankan dari akar proyek:
    python scripts/make_ppt.py
Keluaran: PPT_Presentasi_Emosi_Suara.pptx
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "output" / "figures"
OUT = ROOT / "PPT_Presentasi_Emosi_Suara.pptx"

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
LIGHT = RGBColor(0xDA, 0xE3, 0xF3)
PALE = RGBColor(0xEF, 0xF3, 0xFA)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
GREY = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xC9, 0xD6, 0xE8)

FONT = "Segoe UI"
W, H = 13.333, 7.5

MODELS = ["SVM-RBF", "Random Forest", "GMM", "HMM"]
ACC = [0.6662, 0.6379, 0.5693, 0.5291]
F1 = [0.6499, 0.6107, 0.5578, 0.5221]
CLASSES = ["netral", "senang", "sedih", "marah"]
F1_CLASS = {
    "SVM-RBF": [0.53, 0.65, 0.63, 0.78],
    "Random Forest": [0.46, 0.61, 0.60, 0.78],
    "GMM": [0.49, 0.49, 0.53, 0.72],
    "HMM": [0.41, 0.52, 0.47, 0.68],
}
COLOR = {"SVM-RBF": "#1F3864", "Random Forest": "#2E75B6",
         "GMM": "#8FAADC", "HMM": "#C55A11"}


# --------------------------------------------------------------------- charts
def chart_metrics() -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 4.3), dpi=200)
    x = np.arange(len(MODELS))
    w = 0.36
    b1 = ax.bar(x - w / 2, ACC, w, label="Akurasi", color="#1F3864")
    b2 = ax.bar(x + w / 2, F1, w, label="F1 macro", color="#C55A11")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.3f}".replace(".", ","),
                        (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=9, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("Skor", fontsize=10)
    ax.grid(axis="y", color="#E3E8EF", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#BFBFBF")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    fig.tight_layout()
    p = FIG / "ppt_metrik_model.png"
    fig.savefig(p, transparent=False, facecolor="white")
    plt.close(fig)
    return p


def chart_per_class() -> Path:
    fig, ax = plt.subplots(figsize=(10.6, 4.2), dpi=200)
    x = np.arange(len(CLASSES))
    w = 0.2
    for i, m in enumerate(MODELS):
        vals = F1_CLASS[m]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=m, color=COLOR[m])
        for r in bars:
            ax.annotate(f"{r.get_height():.2f}".replace(".", ","),
                        (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=8.5, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CLASSES], fontsize=11)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("F1 per kelas", fontsize=10)
    ax.grid(axis="y", color="#E3E8EF", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#BFBFBF")
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    p = FIG / "ppt_f1_per_kelas.png"
    fig.savefig(p, transparent=False, facecolor="white")
    plt.close(fig)
    return p


def chart_flow() -> Path:
    """Alur penelitian versi lanskap, dibuat khusus untuk slide."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, head, body, fc, ec, tc="#1F3864", pill=False):
        r = 0.26 if pill else 0.1
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            linewidth=1.1, facecolor=fc, edgecolor=ec))
        if body:
            ax.text(x + w / 2, y + h - 0.23, head, ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color=tc)
            ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center",
                    va="center", fontsize=8.4, color="#404040", linespacing=1.45)
        else:
            ax.text(x + w / 2, y + h / 2, head, ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#7F8C9B",
                                    lw=1.1, shrinkA=0, shrinkB=0,
                                    mutation_scale=11))

    def hline(x1, x2, y):
        ax.plot([x1, x2], [y, y], color="#7F8C9B", lw=1.1, solid_capstyle="butt")

    PROC, EDGE = "#DAE3F3", "#8EA9DB"

    # Baris 1
    box(0.97, 4.35, 1.00, 0.80, "START", None, "#1F3864", "#1F3864",
        tc="white", pill=True)
    box(2.39, 4.35, 2.20, 0.80, "Input",
        "RAVDESS 1.440 WAV\n48 kHz, 24 aktor", PROC, EDGE)
    box(5.01, 4.35, 2.50, 0.80, "Metadata",
        "672 × 19 kolom\nMD5, RMS, durasi", PROC, EDGE)
    box(7.93, 4.35, 3.10, 0.80, "Ekstraksi fitur",
        "F0 · energi · 13 MFCC per frame", PROC, EDGE)

    for x1, x2 in [(1.97, 2.39), (4.59, 5.01), (7.51, 7.93)]:
        arrow(x1, 4.75, x2, 4.75)

    # Bus menuju tiga model
    hline(2.45, 9.48, 4.08)
    arrow(9.48, 4.35, 9.48, 4.08)
    for xc in (2.45, 6.00, 9.55):
        arrow(xc, 4.08, xc, 3.78)

    # Baris 2: tiga jalur
    box(0.95, 2.85, 3.00, 0.93, "Baseline statis",
        "SVM-RBF · Random Forest\n42 fitur utterance", "#EAF0F8", "#8FAADC")
    box(4.50, 2.85, 3.00, 0.93, "Pembanding selevel",
        "GMM 8 komponen\nsekuens MFCC", "#DEEBF7", "#2E75B6")
    box(8.05, 2.85, 3.00, 0.93, "Metode utama",
        "HMM 4 state, transisi bebas", "#FBE5D6", "#C55A11",
        tc="#C55A11")

    # Bus menuju evaluasi
    hline(2.45, 9.55, 2.56)
    for xc in (2.45, 6.00, 9.55):
        arrow(xc, 2.85, xc, 2.56)
    arrow(6.00, 2.56, 6.00, 2.28)

    # Baris 3
    box(3.50, 1.45, 5.00, 0.82, "Evaluasi",
        "GroupKFold 5 fold per aktor\nakurasi · macro-F1", PROC, EDGE)
    arrow(6.00, 1.45, 6.00, 0.92)

    # Baris 4
    box(5.25, 0.35, 1.50, 0.57, "END", None, "#1F3864", "#1F3864",
        tc="white", pill=True)

    fig.tight_layout(pad=0.1)
    p = FIG / "ppt_alur_penelitian.png"
    fig.savefig(p, transparent=False, facecolor="white")
    plt.close(fig)
    return p


# -------------------------------------------------------------------- helpers
def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def textbox(slide, l, t, w, h):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return tf


def para(tf, text, size=15, color=GREY, bold=False, first=False,
         space_after=9, space_before=0, line=1.2, align=None, font=FONT):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.text = text
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = line
    if align is not None:
        p.alignment = align
    for r in p.runs:
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.bold = bold
        r.font.name = font
    return p


def head(slide, kicker, title, size=28):
    tf = textbox(slide, 0.75, 0.42, 11.9, 0.34)
    para(tf, kicker.upper(), size=11, color=BLUE, bold=True, first=True,
         space_after=0)
    tf = textbox(slide, 0.75, 0.78, 11.9, 0.95)
    para(tf, title, size=size, color=NAVY, bold=True, first=True,
         space_after=0, line=1.05)
    bar = slide.shapes.add_shape(1, Inches(0.75), Inches(1.62), Inches(1.1),
                                 Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    bar.shadow.inherit = False


def footer(slide, idx):
    tf = textbox(slide, 0.75, 7.02, 9.0, 0.3)
    para(tf, "Pengenalan Emosi Suara  ·  MFCC + HMM", size=9.5, color=GREY,
         first=True, space_after=0)
    tf = textbox(slide, 11.9, 7.02, 0.7, 0.3)
    para(tf, str(idx), size=9.5, color=GREY, first=True, space_after=0,
         align=PP_ALIGN.RIGHT)


def bullets(slide, items, l, t, w, h, size=15, gap=11):
    tf = textbox(slide, l, t, w, h)
    for i, item in enumerate(items):
        p = para(tf, f"•   {item}", size=size, first=(i == 0),
                 space_after=gap, line=1.25)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.3))))
        pPr.set("indent", str(-int(Inches(0.3))))


def card(slide, l, t, w, h, title, lines, accent=NAVY):
    box = slide.shapes.add_shape(5, Inches(l), Inches(t), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = PALE
    box.line.color.rgb = LINE
    box.line.width = Pt(0.75)
    box.shadow.inherit = False
    box.adjustments[0] = 0.05

    tf = textbox(slide, l + 0.32, t + 0.25, w - 0.6, 0.4)
    para(tf, title, size=14.5, color=accent, bold=True, first=True,
         space_after=0)

    line = slide.shapes.add_shape(1, Inches(l + 0.32), Inches(t + 0.7),
                                  Inches(0.62), Inches(0.045))
    line.fill.solid()
    line.fill.fore_color.rgb = accent
    line.line.fill.background()
    line.shadow.inherit = False

    tf = textbox(slide, l + 0.32, t + 0.92, w - 0.6, h - 1.1)
    for i, ln in enumerate(lines):
        para(tf, ln, size=11.5, color=GREY, first=(i == 0), space_after=7,
             line=1.22)


def table(slide, rows, l, t, w, col_w, row_h=0.42, head_size=12,
          body_size=12, highlight=None):
    n_rows = len(rows)
    n_cols = len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(l), Inches(t),
                                   Inches(w), Inches(row_h * n_rows))
    tbl = shape.table
    tbl.first_row = True
    tbl.horz_banding = False
    for i, cw in enumerate(col_w):
        tbl.columns[i].width = Inches(cw)
    for r in range(n_rows):
        tbl.rows[r].height = Inches(row_h)
        for c in range(n_cols):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.12)
            cell.margin_right = Inches(0.1)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight is not None and r == highlight:
                cell.fill.fore_color.rgb = RGBColor(0xFC, 0xE4, 0xD6)
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else PALE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = str(rows[r][c])
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            for run in p.runs:
                run.font.size = Pt(head_size if r == 0 else body_size)
                run.font.name = FONT
                run.font.bold = (r == 0) or (highlight is not None
                                             and r == highlight)
                run.font.color.rgb = WHITE if r == 0 else RGBColor(0x33, 0x33,
                                                                  0x33)


def picture(slide, path, l, t, max_w, max_h):
    iw, ih = Image.open(path).size
    ratio = iw / ih
    w, h = max_w, max_w / ratio
    if h > max_h:
        h, w = max_h, max_h * ratio
    left = l + (max_w - w) / 2
    top = t + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                             Inches(w), Inches(h))


def note(slide, text, l, t, w):
    tf = textbox(slide, l, t, w, 0.5)
    para(tf, text, size=10.5, color=GREY, first=True, space_after=0,
         line=1.15)


def fold_diagram(slide, l, t):
    """Ilustrasi GroupKFold 5 fold: satu blok uji per baris."""
    cw, ch, gap = 0.52, 0.28, 0.05
    n = 5
    for r in range(n):
        tf = textbox(slide, l - 0.78, t + r * (ch + gap) + 0.03, 0.7, 0.25)
        para(tf, f"Fold {r + 1}", size=9, color=GREY, first=True,
             space_after=0, align=PP_ALIGN.RIGHT)
        for c in range(n):
            cell = slide.shapes.add_shape(
                1, Inches(l + c * (cw + gap)), Inches(t + r * (ch + gap)),
                Inches(cw), Inches(ch))
            cell.line.color.rgb = WHITE
            cell.line.width = Pt(0.75)
            cell.shadow.inherit = False
            cell.fill.solid()
            if c == r:
                cell.fill.fore_color.rgb = ORANGE
            else:
                cell.fill.fore_color.rgb = LIGHT

    tf = textbox(slide, l, t + n * (ch + gap) + 0.05, 2.9, 0.25)
    para(tf, "5 kelompok aktor", size=9, color=GREY, first=True,
         space_after=0)

    for i, (col, txt) in enumerate([(LIGHT, "latih"), (ORANGE, "uji")]):
        sw = slide.shapes.add_shape(1, Inches(l + i * 1.3),
                                    Inches(t + n * (ch + gap) + 0.42),
                                    Inches(0.22), Inches(0.14))
        sw.fill.solid()
        sw.fill.fore_color.rgb = col
        sw.line.fill.background()
        sw.shadow.inherit = False
        tf = textbox(slide, l + i * 1.3 + 0.3,
                     t + n * (ch + gap) + 0.36, 0.8, 0.25)
        para(tf, txt, size=9, color=GREY, first=True, space_after=0)


# --------------------------------------------------------------------- slides
def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    chart_metrics()
    chart_per_class()
    chart_flow()

    # 1. Judul -------------------------------------------------------------
    s = blank(prs)
    bg = s.shapes.add_shape(1, 0, 0, Inches(W), Inches(H))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    bg.shadow.inherit = False

    acc = s.shapes.add_shape(1, Inches(0.9), Inches(1.25), Inches(1.3),
                             Inches(0.06))
    acc.fill.solid()
    acc.fill.fore_color.rgb = ORANGE
    acc.line.fill.background()
    acc.shadow.inherit = False

    tf = textbox(s, 0.9, 1.55, 11.4, 0.4)
    para(tf, "TUGAS AKHIR PENGOLAHAN SINYAL DIGITAL", size=13, color=LIGHT,
         bold=True, first=True, space_after=0)

    tf = textbox(s, 0.9, 2.15, 11.5, 2.6)
    para(tf, "Pengenalan Emosi (Marah, Bahagia, Netral, Sedih) "
             "Berdasarkan Suara Menggunakan Ekstraksi Fitur MFCC Berbasis "
             "Hamming Window dan FFT dengan Klasifikasi Hidden Markov Model "
             "(HMM)", size=25, color=WHITE, bold=True, first=True,
         space_after=0, line=1.18)

    tf = textbox(s, 0.9, 4.45, 11.4, 0.6)
    para(tf, "Studi perbandingan tiga keluarga model pada data RAVDESS, "
             "dievaluasi terpisah antar aktor", size=14.5,
         color=RGBColor(0xA9, 0xBD, 0xDE), first=True, space_after=0)

    tf = textbox(s, 0.9, 5.35, 11.4, 0.5)
    para(tf, "RAVDESS  ·  24 aktor  ·  671 rekaman  ·  4 kelas emosi",
         size=14, color=LIGHT, first=True, space_after=0)

    line = s.shapes.add_shape(1, Inches(0.9), Inches(5.95), Inches(11.4),
                              Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0x3C, 0x5A, 0x8C)
    line.line.fill.background()
    line.shadow.inherit = False

    tf = textbox(s, 0.9, 6.2, 8.0, 0.9)
    para(tf, "[Nama Mahasiswa]  ·  [NIM]", size=13, color=WHITE, bold=True,
         first=True, space_after=2)
    para(tf, "S1 Sains Data, FMIPA, Universitas Negeri Surabaya  ·  2026",
         size=11.5, color=LIGHT, space_after=0)

    # 2. Latar belakang ----------------------------------------------------
    s = blank(prs)
    head(s, "Pendahuluan", "Mengapa emosi pada suara?")
    bullets(s, [
        "Ucapan membawa dua lapis informasi: kata yang diucapkan dan cara "
        "mengucapkannya. Emosi ada di lapis kedua.",
        "Pendengar mengenali marah, sedih, atau senang dari tinggi nada, "
        "kerasnya suara, dan warna spektrum, bukan dari isi kalimat.",
        "Sistem pengenal emosi berguna untuk interaksi manusia–mesin, "
        "analisis rekaman layanan, dan pemantauan kondisi bicara.",
        "Bagi pengolahan sinyal digital, emosi adalah perubahan spektrum "
        "waktu-singkat. Karena itu perlu framing, windowing, dan FFT sebelum "
        "bisa diklasifikasi.",
        "Emosi juga berlangsung sebagai urutan keadaan, bukan satu potret "
        "statis. Inilah alasan HMM dipilih sebagai model utama.",
    ], 0.85, 1.95, 11.6, 4.6, size=15.5)
    footer(s, 2)

    # 3. Tujuan & ruang lingkup -------------------------------------------
    s = blank(prs)
    head(s, "Pendahuluan", "Tujuan dan ruang lingkup")
    card(s, 0.75, 1.95, 5.75, 2.95, "Tujuan", [
        "Membangun pipeline PSD lengkap: preprocessing, ekstraksi MFCC "
        "berbasis Hamming window dan FFT, lalu klasifikasi.",
        "Menguji HMM sebagai pengklasifikasi utama untuk empat emosi.",
        "Membandingkan HMM dengan GMM sebagai pembanding selevel, serta "
        "SVM-RBF dan Random Forest sebagai baseline statis.",
    ], accent=NAVY)
    card(s, 6.85, 1.95, 5.75, 2.95, "Ruang lingkup", [
        "Dataset RAVDESS: akting, bahasa Inggris, dua kalimat tetap.",
        "Empat kelas: netral, senang, sedih, marah.",
        "Fitur: 13 MFCC per frame, ditambah F0 dan energi RMS sebagai fitur "
        "prosodik.",
        "Metrik utama macro-F1 karena jumlah kelas tidak seimbang.",
    ], accent=BLUE)

    tf = textbox(s, 0.75, 5.25, 11.85, 0.7)
    para(tf, "Batas yang disengaja: bukan pengenalan emosi spontan, bukan "
             "penutur Indonesia, dan bukan perbandingan classifier yang "
             "sepenuhnya setara.", size=12, color=GREY, first=True,
         space_after=0, line=1.2)
    footer(s, 3)

    # 4. Dataset ----------------------------------------------------------
    s = blank(prs)
    head(s, "Data", "Dataset RAVDESS")
    bullets(s, [
        "1.440 rekaman WAV 48 kHz dari 24 aktor, 12 pria dan 12 wanita.",
        "Empat emosi diambil: netral, senang, sedih, marah.",
        "Satu duplikat identik terdeteksi lewat MD5 dan dibuang, menyisakan "
        "671 rekaman untuk dimodelkan.",
        "Kelas tidak seimbang: netral hanya tersedia pada intensitas normal.",
    ], 0.85, 1.95, 5.9, 3.4, size=14)
    table(s, [
        ["Emosi", "Jumlah", "Porsi"],
        ["Netral", "96", "14,3%"],
        ["Senang", "191", "28,5%"],
        ["Sedih", "192", "28,6%"],
        ["Marah", "192", "28,6%"],
        ["Total", "671", "100%"],
    ], 0.85, 4.55, 5.6, [2.4, 1.6, 1.6], row_h=0.36, body_size=11.5)
    picture(s, FIG / "2_waveform_4emosi.png", 7.0, 1.85, 5.6, 4.7)
    note(s, "Empat emosi, satu aktor, kalimat yang sama. Perbedaan yang "
            "tersisa murni berasal dari cara pengucapan.", 7.0, 6.55, 5.6)
    footer(s, 4)

    # 5. Alur -------------------------------------------------------------
    s = blank(prs)
    head(s, "Metode", "Alur penelitian")
    tf = textbox(s, 0.85, 1.72, 11.6, 0.4)
    para(tf, "Satu pipeline, tiga jalur model, satu protokol evaluasi yang "
             "sama untuk semuanya.", size=12, color=GREY, first=True,
         space_after=0)
    picture(s, FIG / "ppt_alur_penelitian.png", 0.55, 2.05, 12.2, 4.9)
    footer(s, 5)

    # 6. Preprocessing ----------------------------------------------------
    s = blank(prs)
    head(s, "Metode", "Preprocessing sinyal")
    bullets(s, [
        "Resample 48 kHz menjadi 16 kHz dan mono, cukup untuk pita bicara.",
        "Pre-emphasis α = 0,97 mengangkat energi frekuensi tinggi yang "
        "teredam artikulasi.",
        "Frame 25 ms (400 sampel) dengan hop 10 ms, lalu Hamming window "
        "untuk menekan kebocoran spektral.",
        "VAD ambang 30 dB di bawah puncak: hanya frame bersuara yang dipakai.",
    ], 0.85, 1.9, 5.4, 2.6, size=12.5)
    table(s, [
        ["Parameter", "Nilai"],
        ["Sample rate", "16 kHz"],
        ["Frame / hop", "400 / 160 sampel"],
        ["Window", "Hamming"],
        ["n_fft", "512"],
        ["Filter mel", "40 (20–7.600 Hz)"],
        ["MFCC", "13 koefisien"],
    ], 0.85, 4.68, 5.4, [2.2, 3.2], row_h=0.29, head_size=10.5,
        body_size=10.5)
    picture(s, FIG / "1_waveform_vad.png", 6.5, 3.3, 6.1, 2.1)
    note(s, "Area berwarna adalah frame yang lolos VAD dan dipakai untuk "
            "menghitung F0 serta energi.", 6.5, 5.7, 6.1)
    footer(s, 6)

    # 7. MFCC -------------------------------------------------------------
    s = blank(prs)
    head(s, "Metode", "Ekstraksi MFCC: Hamming window dan FFT")
    bullets(s, [
        "FFT 512 titik per frame menghasilkan spektrum daya.",
        "40 filter mel pada 20–7.600 Hz meniru resolusi telinga: rapat di "
        "frekuensi rendah, renggang di tinggi.",
        "Logaritma pada energi tiap filter mengubahnya ke skala persepsi.",
        "DCT menghasilkan 13 koefisien cepstral per frame.",
        "Ringkasan mean dan std dipakai model statis; deret frame dengan CMVN "
        "per rekaman dipakai GMM dan HMM.",
    ], 0.85, 1.95, 6.9, 4.2, size=13.5)
    picture(s, FIG / "4_alur_mfcc.png", 8.05, 1.75, 4.5, 5.15)

    chain = s.shapes.add_shape(5, Inches(0.85), Inches(5.55), Inches(6.7),
                               Inches(0.72))
    chain.fill.solid()
    chain.fill.fore_color.rgb = PALE
    chain.line.color.rgb = LINE
    chain.line.width = Pt(0.75)
    chain.shadow.inherit = False
    chain.adjustments[0] = 0.16
    tf = chain.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.2)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, "frame  →  FFT 512  →  40 filter mel  →  log  →  DCT  →  13 MFCC",
         size=12.5, color=NAVY, bold=True, first=True, space_after=0,
         align=PP_ALIGN.CENTER)
    footer(s, 7)

    # 8. Fitur prosodik ---------------------------------------------------
    s = blank(prs)
    head(s, "Metode", "Fitur prosodik dan normalisasi per aktor")
    bullets(s, [
        "F0 diukur dengan algoritma YIN pada rentang 60–400 Hz.",
        "YIN dijalankan pada sinyal asli, tanpa pre-emphasis, karena "
        "penajaman frekuensi tinggi merusak estimasi periode.",
        "Energi RMS diubah ke dB, lalu dirata-ratakan hanya pada frame "
        "bersuara.",
        "Normalisasi per aktor: F0 menjadi semiton relatif median aktor, "
        "energi menjadi selisih terhadap median aktor.",
        "Tujuannya membuang baseline gain dan nada dasar tiap pembicara.",
    ], 0.85, 1.95, 6.5, 4.4, size=14.5)
    table(s, [
        ["Emosi", "F0 (st)", "Energi (dB)"],
        ["Marah", "+1,59", "+9,67"],
        ["Senang", "+1,15", "+3,32"],
        ["Sedih", "−0,93", "−5,37"],
        ["Netral", "−3,14", "−5,70"],
    ], 7.75, 2.05, 4.8, [1.8, 1.5, 1.5], row_h=0.56, body_size=13)
    note(s, "Median fitur per emosi setelah normalisasi aktor. Marah paling "
            "tinggi dan paling keras; netral paling rendah dan paling pelan.",
         7.75, 5.0, 4.8)
    footer(s, 8)

    # 9. Model ------------------------------------------------------------
    s = blank(prs)
    head(s, "Metode", "Tiga keluarga model, satu protokol uji")
    card(s, 0.75, 1.95, 3.9, 3.05, "Baseline statis", [
        "SVM-RBF: 42 fitur utterance (6 prosodik + 26 MFCC), imputer median, "
        "StandardScaler, class weight seimbang.",
        "Random Forest: 400 pohon, class weight seimbang.",
        "Mewakili pendekatan tanpa urutan waktu.",
    ], accent=NAVY)
    card(s, 4.85, 1.95, 3.9, 3.05, "Pembanding selevel", [
        "GMM per kelas: 8 komponen Gaussian, covariance diagonal.",
        "Skor rekaman = total log-likelihood sekuens MFCC.",
        "Tidak memodelkan transisi antar keadaan.",
    ], accent=BLUE)
    card(s, 8.95, 1.95, 3.9, 3.05, "Metode utama", [
        "HMM per kelas: 4 state, emisi Gaussian diagonal.",
        "Transisi dipelajari bebas oleh Baum–Welch, 100 iterasi.",
        "Skor rekaman = log-likelihood dibagi jumlah frame, agar adil antar "
        "durasi.",
    ], accent=ORANGE)

    tf = textbox(s, 0.75, 5.35, 11.85, 0.7)
    para(tf, "Ketiganya diuji pada split GroupKFold yang identik, sehingga "
             "perbedaan skor hanya berasal dari model dan representasinya.",
         size=12, color=GREY, first=True, space_after=0, line=1.2)
    footer(s, 9)

    # 10. Evaluasi --------------------------------------------------------
    s = blank(prs)
    head(s, "Metode", "Protokol evaluasi")
    bullets(s, [
        "GroupKFold 5 fold berdasarkan actor_id: seluruh rekaman seorang "
        "aktor hanya ada di latih atau uji, tidak keduanya.",
        "Prediksi out-of-fold digabung menjadi 671 prediksi, jadi setiap "
        "rekaman diuji tepat sekali.",
        "Metrik: akurasi, balanced accuracy, dan macro-F1 sebagai acuan "
        "utama.",
        "Macro-F1 dipilih karena kelas netral hanya 96 rekaman; akurasi "
        "sendiri akan didominasi kelas besar.",
        "Hyperparameter ditetapkan di awal, tidak disetel pada fold uji.",
    ], 0.85, 1.95, 7.0, 4.0, size=13)

    fold_diagram(s, 8.75, 2.55)
    note(s, "Satu blok aktor menjadi data uji di tiap fold, sisanya latih. "
            "Tidak ada aktor yang muncul di dua sisi sekaligus.",
         8.1, 5.05, 4.5)
    footer(s, 10)

    # 11. Hasil utama -----------------------------------------------------
    s = blank(prs)
    head(s, "Hasil", "Perbandingan empat model")
    table(s, [
        ["Model", "Akurasi", "Balanced acc", "F1 macro"],
        ["SVM-RBF", "0,666", "0,657", "0,650"],
        ["Random Forest", "0,638", "0,604", "0,611"],
        ["GMM", "0,569", "0,568", "0,558"],
        ["HMM (utama)", "0,529", "0,537", "0,522"],
    ], 0.75, 2.0, 6.0, [2.3, 1.25, 1.35, 1.1], row_h=0.5, body_size=12.5,
        highlight=4)
    note(s, "Prediksi out-of-fold, 671 rekaman, split yang sama untuk semua "
            "model.", 0.75, 4.55, 6.0)

    tf = textbox(s, 0.75, 5.35, 5.9, 1.0)
    para(tf, "HMM tertinggal 0,128 dari SVM-RBF, tetapi hanya 0,036 dari "
             "GMM, pembanding selevelnya.", size=12.5, color=ORANGE,
         bold=True, first=True, space_after=0, line=1.25)
    picture(s, FIG / "ppt_metrik_model.png", 6.95, 1.85, 5.6, 4.6)
    footer(s, 11)

    # 12. F1 per kelas ----------------------------------------------------
    s = blank(prs)
    head(s, "Hasil", "F1 per kelas emosi")
    picture(s, FIG / "ppt_f1_per_kelas.png", 0.6, 1.72, 12.1, 4.1)
    tf = textbox(s, 0.85, 5.95, 11.6, 0.9)
    para(tf, "Marah paling konsisten dikenali semua model (F1 0,68–0,78). "
             "Netral paling sulit (0,41–0,53) karena paling sering tertukar "
             "dengan sedih.", size=12, color=GREY, first=True, space_after=0,
         line=1.2)
    footer(s, 12)

    # 13. Pembahasan ------------------------------------------------------
    s = blank(prs)
    head(s, "Pembahasan", "Apa yang ditunjukkan angka ini")
    bullets(s, [
        "SVM-RBF tertinggi (0,650), tetapi memakai vektor utterance 42 fitur. "
        "GMM dan HMM memakai sekuens per frame, jadi ketiganya tidak "
        "sepenuhnya setara.",
        "Perbandingan yang setara adalah GMM lawan HMM: keduanya menerima "
        "sekuens MFCC identik dan split yang sama.",
        "GMM 0,558 masih di atas HMM 0,522. Selisihnya tipis, 0,036, jauh "
        "lebih kecil daripada konfigurasi HMM transisi tetap yang mencapai "
        "selisih 0,130.",
        "Artinya HMM sensitif terhadap struktur transisi dan jumlah state, "
        "bukan otomatis lebih baik atau lebih buruk.",
        "Kesalahan dominan berbeda tiap model: SVM banyak menukar sedih ke "
        "netral, Random Forest menukar senang ke marah.",
    ], 0.85, 1.95, 11.5, 3.9, size=14.5)

    call = s.shapes.add_shape(5, Inches(0.85), Inches(5.72), Inches(11.55),
                              Inches(0.72))
    call.fill.solid()
    call.fill.fore_color.rgb = RGBColor(0xFC, 0xE4, 0xD6)
    call.line.color.rgb = RGBColor(0xE8, 0xB4, 0x95)
    call.line.width = Pt(0.75)
    call.shadow.inherit = False
    call.adjustments[0] = 0.14
    tf = call.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.3)
    tf.margin_right = Inches(0.3)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, "Pada konfigurasi ini HMM belum mengungguli GMM, dan itu "
             "dilaporkan apa adanya, bukan diputar menjadi kemenangan HMM.",
         size=13, color=RGBColor(0x8C, 0x3D, 0x0A), bold=True, first=True,
         space_after=0, line=1.15, align=PP_ALIGN.LEFT)
    footer(s, 13)

    # 14. Keterbatasan ----------------------------------------------------
    s = blank(prs)
    head(s, "Diskusi", "Keterbatasan")
    bullets(s, [
        "671 rekaman dari 24 aktor, kelas tidak seimbang; hasil khusus untuk "
        "sampel ini.",
        "RAVDESS adalah akting dalam bahasa Inggris dengan dua kalimat tetap, "
        "bukan emosi spontan atau penutur Indonesia.",
        "Intensitas terkait label: netral hanya intensitas normal, kelas lain "
        "mencakup normal dan kuat.",
        "Hanya lima pembagian diuji dan variasi antar fold besar, sehingga "
        "selisih kecil antar model belum bisa disebut signifikan.",
        "Hyperparameter tidak disetel lewat nested cross-validation penuh.",
    ], 0.85, 1.95, 11.5, 4.7, size=15.5, gap=20)
    footer(s, 14)

    # 15. Kesimpulan ------------------------------------------------------
    s = blank(prs)
    head(s, "Penutup", "Kesimpulan")
    bullets(s, [
        "Pipeline PSD berjalan: preprocessing, MFCC berbasis Hamming window "
        "dan FFT, lalu klasifikasi empat emosi.",
        "HMM 4 state dengan transisi bebas mencapai akurasi 0,529 dan "
        "macro-F1 0,522.",
        "GMM mencapai 0,558 dan SVM-RBF 0,650, sehingga HMM belum unggul pada "
        "konfigurasi ini.",
        "Sumbangan utama bukan skor tertinggi, melainkan evaluasi "
        "actor-independent dan perbandingan tiga keluarga model pada "
        "representasi yang sama.",
        "Langkah lanjut: tambahkan F0, energi, dan delta MFCC per frame, "
        "variasikan jumlah state, lalu uji pada korpus bahasa Indonesia.",
    ], 0.85, 1.95, 11.5, 4.3, size=14.5)

    tf = textbox(s, 0.85, 6.35, 11.5, 0.4)
    para(tf, "Terima kasih  ·  pertanyaan dan masukan sangat diterima",
         size=12.5, color=BLUE, bold=True, first=True, space_after=0)
    footer(s, 15)

    prs.save(OUT)
    print(f"tersimpan: {OUT}")
    print(f"slide    : {len(prs.slides)}")


if __name__ == "__main__":
    build()
