"""GUI demo klasifikasi emosi suara memakai GMM dan HMM."""

from pathlib import Path
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

try:
    import winsound
except ImportError:
    winsound = None

CLASSES = ["netral", "senang", "sedih", "marah"]
SR = 16000
FRAME = 400
HOP = 160
N_FFT = 512
N_MELS = 40
N_MFCC = 13
PREEMPH = 0.97

PROJECT = Path(__file__).resolve().parent.parent
DEMO_DIR = PROJECT / "output" / "demo_pipeline"
EVAL_DIR = PROJECT / "output" / "model_evaluation"

BG = "#f3f5f7"
CARD = "#ffffff"
ACCENT = "#2f5d8a"
MUTED = "#6b7280"
TEXT = "#111827"

MODEL_KEYS = {
    "SVM": "SVM pitch-energy",
    "RF": "RF pitch-energy",
    "GMM": "GMM",
    "HMM": "HMM",
}
MODEL_INPUT = {
    "SVM": "pitch + energi",
    "RF": "pitch + energi",
    "GMM": "MFCC per frame",
    "HMM": "MFCC per frame",
}


def format_pct(value):
    return f"{value * 100:.1f}%".replace(".", ",")


def format_score(value):
    return f"{value:.3f}".replace(".", ",")


def format_decimal(value):
    return f"{value:.2f}".replace(".", ",")


def extract_sequence(audio_path):
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"file audio tidak ditemukan: {audio_path}")
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)
    if audio.size < SR:
        raise ValueError("audio terlalu pendek; diperlukan sedikitnya 1 detik")

    audio_pre = librosa.effects.preemphasis(audio, coef=PREEMPH)
    intervals = librosa.effects.split(
        audio, top_db=30, frame_length=FRAME, hop_length=HOP
    )
    n_frames = 1 + len(audio) // HOP
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in intervals:
        mask[start // HOP:min(end // HOP + 1, n_frames)] = True

    mel = librosa.feature.melspectrogram(
        y=audio_pre,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=FRAME,
        n_mels=N_MELS,
        fmin=20,
        fmax=SR / 2 - 400,
        window="hamming",
    )
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)[:, :n_frames]
    sequence = mfcc[:, :min(mfcc.shape[1], len(mask))][:, mask[:mfcc.shape[1]]].T.astype(np.float32)
    if len(sequence) == 0:
        raise ValueError("VAD tidak menemukan frame bersuara; periksa audio dan level rekaman")
    if len(sequence) > 1:
        sequence = (sequence - sequence.mean(axis=0)) / (sequence.std(axis=0) + 1e-8)

    info = {
        "duration_seconds": len(audio) / SR,
        "voiced_frames": len(sequence),
        "voiced_fraction": float(mask.mean()),
    }
    return audio, sequence, info


def score_audio(audio_path, models):
    _, sequence, info = extract_sequence(audio_path)
    scores = {}
    for name, class_models in models.items():
        scores[name] = {}
        for emotion, model in class_models.items():
            if name == "GMM":
                scores[name][emotion] = float(model.score_samples(sequence).mean())
            else:
                scores[name][emotion] = float(model.score(sequence) / len(sequence))
    return scores, info


class DemoApp(tk.Tk):
    def __init__(self, models, metrics):
        super().__init__()
        self.models = models
        self.metrics = metrics
        self.audio_path = None
        self.last_scores = {}
        self.row_ids = {}

        self.title("Demo Klasifikasi Emosi Suara")
        self.geometry("1220x880")
        self.minsize(1120, 840)
        self.configure(bg=BG)

        self._build_style()
        self._build_layout()
        self._set_default_audio()

        self.bind("<Return>", lambda event: self.predict())

    def _build_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"), background=BG)
        style.configure("Sub.TLabel", foreground=MUTED, background=BG)
        style.configure("TLabelframe", background=BG)
        style.configure("TLabelframe.Label", background=BG, font=("Segoe UI", 10, "bold"))
        style.configure("Treeview", rowheight=30, font=("Segoe UI", 10),
                        background=CARD, fieldbackground=CARD)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))

    def _build_layout(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 8))
        ttk.Label(header, text="Demo Klasifikasi Emosi Suara", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="GMM dan HMM · MFCC 13 per frame · RAVDESS 4 kelas",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        audio_frame = ttk.LabelFrame(self, text="Audio")
        audio_frame.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))
        audio_frame.columnconfigure(0, weight=1)

        self.path_var = tk.StringVar()
        ttk.Entry(audio_frame, textvariable=self.path_var, state="readonly").grid(
            row=0, column=0, sticky="ew", padx=(10, 8), pady=10
        )
        ttk.Button(audio_frame, text="Pilih file...", command=self.choose_file).grid(
            row=0, column=1, padx=(0, 8), pady=10
        )
        self.play_button = tk.Button(
            audio_frame, text="Putar", command=self.play_audio,
            bg="#e5e7eb", fg=TEXT, relief="flat", padx=14, pady=6, cursor="hand2",
        )
        self.play_button.grid(row=0, column=2, padx=(0, 8), pady=10)
        self.stop_button = tk.Button(
            audio_frame, text="Hentikan", command=self.stop_audio,
            bg="#e5e7eb", fg=TEXT, relief="flat", padx=14, pady=6,
            state="disabled", cursor="hand2",
        )
        self.stop_button.grid(row=0, column=3, padx=(0, 8), pady=10)
        self.predict_button = tk.Button(
            audio_frame, text="Prediksi emosi", command=self.predict,
            bg=ACCENT, fg="white", activebackground="#244a6e", activeforeground="white",
            relief="flat", padx=16, pady=6, cursor="hand2",
            font=("Segoe UI", 10, "bold"),
        )
        self.predict_button.grid(row=0, column=4, padx=(0, 10), pady=10)

        if winsound is None:
            self.play_button.configure(state="disabled")

        headline_card = tk.Frame(self, bg=CARD, highlightbackground="#e5e7eb", highlightthickness=1)
        headline_card.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 10))
        self.headline = tk.Label(
            headline_card, text="Pilih audio, lalu klik Prediksi emosi.",
            bg=CARD, fg=ACCENT, font=("Segoe UI", 13, "bold"), anchor="w", padx=14, pady=12,
        )
        self.headline.pack(fill="x")

        table_frame = ttk.LabelFrame(self, text="Prediksi tiap model")
        table_frame.grid(row=3, column=0, sticky="nsew", padx=16, pady=(0, 10))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        columns = ("model", "input", "prediksi", "akurasi", "f1", "catatan")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=4)
        headings = {
            "model": "Model",
            "input": "Input",
            "prediksi": "Prediksi",
            "akurasi": "Akurasi uji",
            "f1": "Macro-F1",
            "catatan": "Catatan",
        }
        widths = {"model": 80, "input": 150, "prediksi": 110,
                  "akurasi": 100, "f1": 100, "catatan": 280}
        for column in columns:
            self.tree.heading(column, text=headings[column])
            self.tree.column(column, width=widths[column],
                             anchor="w" if column in {"input", "catatan"} else "center")
        self.tree.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 4))
        self.tree.tag_configure("muted", foreground=MUTED)

        for name in ["SVM", "RF", "GMM", "HMM"]:
            metric = self.metrics.loc[MODEL_KEYS[name]]
            note = "butuh baseline aktor" if name in {"SVM", "RF"} else ""
            iid = self.tree.insert(
                "", "end",
                values=(name, MODEL_INPUT[name], "—", format_pct(metric.accuracy),
                        format_score(metric.macro_f1), note),
                tags=("muted",) if name in {"SVM", "RF"} else (),
            )
            self.row_ids[name] = iid

        tk.Label(
            table_frame,
            text="SVM dan RF memakai fitur relatif baseline aktor, jadi belum dijalankan untuk audio baru.",
            bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 6))

        chart_frame = ttk.LabelFrame(self, text="Skor tiap kelas (skala relatif)")
        chart_frame.grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 10))
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.columnconfigure(1, weight=1)
        self.canvases = {}
        for column, name in enumerate(["GMM", "HMM"]):
            box = ttk.Frame(chart_frame)
            box.grid(row=0, column=column, sticky="ew", padx=8, pady=(6, 8))
            tk.Label(box, text=name, bg=BG, fg=TEXT,
                     font=("Segoe UI", 10, "bold")).pack(anchor="w")
            canvas = tk.Canvas(box, height=150, bg=CARD,
                               highlightthickness=1, highlightbackground="#e5e7eb")
            canvas.pack(fill="both", expand=True, pady=(4, 0))
            canvas.bind("<Configure>", lambda event, model=name: self._redraw(model))
            self.canvases[name] = canvas
            self._draw_placeholder(canvas)

        self.status = tk.Label(
            self, text="Siap.", bg="#e5e7eb", fg="#374151",
            anchor="w", padx=12, pady=6, font=("Segoe UI", 9),
        )
        self.status.grid(row=5, column=0, sticky="ew")

    def _display_path(self, path):
        try:
            return str(path.resolve().relative_to(PROJECT))
        except ValueError:
            return str(path)

    def _set_default_audio(self):
        candidates = sorted((PROJECT / "data" / "demo").glob("*"))
        if candidates:
            self.audio_path = candidates[0]
            self.path_var.set(self._display_path(self.audio_path))
            self.status.configure(text="Audio contoh dimuat. Klik Prediksi emosi.")

    def _draw_placeholder(self, canvas):
        canvas.delete("all")
        canvas.create_text(12, 75, text="Belum ada audio", anchor="w",
                           fill=MUTED, font=("Segoe UI", 10))

    def _redraw(self, name):
        if name in self.last_scores:
            self._draw_scores(name, self.last_scores[name])
        else:
            self._draw_placeholder(self.canvases[name])

    def _draw_scores(self, name, scores):
        canvas = self.canvases[name]
        canvas.delete("all")
        width = canvas.winfo_width()
        if width < 120:
            width = 420
        label_x = 12
        bar_x = 84
        bar_max = max(width - bar_x - 90, 120)
        values = [scores[emotion] for emotion in CLASSES]
        span = max(values) - min(values)
        best = max(scores, key=scores.get)
        for index, emotion in enumerate(CLASSES):
            y = 18 + index * 32
            value = scores[emotion]
            ratio = 0.5 if span <= 1e-9 else (value - min(values)) / span
            length = 8 + ratio * (bar_max - 8)
            color = ACCENT if emotion == best else "#c3cfde"
            canvas.create_text(label_x, y, text=emotion, anchor="w",
                               fill=TEXT, font=("Segoe UI", 10))
            canvas.create_rectangle(bar_x, y - 8, bar_x + length, y + 8,
                                    fill=color, outline="")
            canvas.create_text(bar_x + length + 8, y, text=format_decimal(value),
                               anchor="w", fill=MUTED, font=("Segoe UI", 9))

    def choose_file(self):
        path = filedialog.askopenfilename(
            title="Pilih audio",
            initialdir=str(PROJECT / "data" / "demo"),
            filetypes=[
                ("Berkas audio", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("Semua berkas", "*.*"),
            ],
        )
        if not path:
            return
        self.audio_path = Path(path)
        self.path_var.set(self._display_path(self.audio_path))
        self.clear_results()
        self.status.configure(text="Audio dipilih. Klik Prediksi emosi.")

    def clear_results(self):
        self.last_scores = {}
        for name in ["GMM", "HMM"]:
            iid = self.row_ids[name]
            values = list(self.tree.item(iid, "values"))
            values[2] = "—"
            self.tree.item(iid, values=values)
            self._draw_placeholder(self.canvases[name])
        self.headline.configure(text="Klik Prediksi emosi untuk memproses audio ini.")

    def play_audio(self):
        if self.audio_path is None:
            messagebox.showinfo("Belum ada audio", "Pilih file audio terlebih dahulu.")
            return
        if winsound is None:
            messagebox.showinfo("Pemutaran tidak tersedia",
                                "Modul winsound hanya tersedia di Windows.")
            return
        try:
            audio, _ = librosa.load(self.audio_path, sr=SR, mono=True)
            preview = Path(tempfile.gettempdir()) / "demo_emosi_preview.wav"
            sf.write(preview, audio, SR)
            winsound.PlaySound(str(preview), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as exc:
            messagebox.showerror("Gagal memutar audio", str(exc))
            return
        self.stop_button.configure(state="normal")
        self.status.configure(text="Memutar audio...")

    def stop_audio(self):
        if winsound is not None:
            winsound.PlaySound(None, winsound.SND_PURGE)
        self.stop_button.configure(state="disabled")
        self.status.configure(text="Pemutaran dihentikan.")

    def predict(self):
        if self.audio_path is None:
            messagebox.showinfo("Belum ada audio", "Pilih file audio terlebih dahulu.")
            return
        self.status.configure(text="Memproses audio...")
        self.update_idletasks()
        try:
            scores, info = score_audio(self.audio_path, self.models)
        except Exception as exc:
            self.status.configure(text="Gagal memproses audio.")
            messagebox.showerror("Gagal memproses audio", str(exc))
            return

        self.last_scores = scores
        for name in ["GMM", "HMM"]:
            predicted = max(scores[name], key=scores[name].get)
            iid = self.row_ids[name]
            values = list(self.tree.item(iid, "values"))
            values[2] = predicted
            self.tree.item(iid, values=values)
            self._draw_scores(name, scores[name])

        gmm_prediction = max(scores["GMM"], key=scores["GMM"].get)
        hmm_prediction = max(scores["HMM"], key=scores["HMM"].get)
        if gmm_prediction == hmm_prediction:
            headline = f"Kedua model memprediksi {gmm_prediction}"
        else:
            headline = f"GMM memprediksi {gmm_prediction} · HMM memprediksi {hmm_prediction}"
        self.headline.configure(text=headline)
        self.status.configure(
            text=f"Durasi {format_decimal(info['duration_seconds'])} detik · "
                 f"{info['voiced_frames']} frame bersuara "
                 f"({format_pct(info['voiced_fraction'])})"
        )


def main():
    if sys.platform == "win32":
        try:
            from ctypes import windll
            windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    model_paths = {
        "GMM": DEMO_DIR / "gmm_emotion.joblib",
        "HMM": DEMO_DIR / "hmm_emotion.joblib",
    }
    missing = [str(path) for path in model_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "model demo belum ada; jalankan notebooks/demo_presentasi.ipynb sekali: "
            + ", ".join(missing)
        )

    models = {name: joblib.load(path) for name, path in model_paths.items()}
    metrics = pd.read_csv(EVAL_DIR / "metrics.csv").set_index("model")
    app = DemoApp(models, metrics)
    app.mainloop()


if __name__ == "__main__":
    main()
