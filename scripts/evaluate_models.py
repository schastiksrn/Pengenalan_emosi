import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT = Path(__file__).resolve().parent.parent
META_PATH = PROJECT / "data" / "processed" / "metadata_ravdess.csv"
FEATURE_PATH = PROJECT / "output" / "features_utterance.csv"
FRAME_PATH = PROJECT / "output" / "features_frames.npz"
OUT_DIR = PROJECT / "output" / "model_evaluation"
CLASSES = ["netral", "senang", "sedih", "marah"]
GENERATIVE_GRID = [3, 5]
PITCH_ENERGY_FEATURES = [
    "f0_rel_semitone", "f0_std_hz", "f0_range_hz",
    "rms_mean_actor_centered", "rms_std_db", "rms_range_db",
]


def fit_class_models(kind, indices, y, sequences, n_components):
    models = {}
    for emotion in CLASSES:
        selected = [sequences[i] for i in indices if y[i] == emotion]
        lengths = [len(sequence) for sequence in selected]
        samples = np.concatenate(selected)
        if kind == "GMM":
            model = GaussianMixture(
                n_components=n_components,
                covariance_type="diag",
                reg_covar=1e-4,
                n_init=1,
                max_iter=100,
                random_state=17,
            )
            model.fit(samples)
        else:
            transitions = np.zeros((n_components, n_components), dtype=float)
            for state in range(n_components):
                if state == n_components - 1:
                    transitions[state, state] = 1.0
                else:
                    transitions[state, state] = 0.7
                    transitions[state, state + 1] = 0.3
            start = np.zeros(n_components, dtype=float)
            start[0] = 1.0
            model = GaussianHMM(
                n_components=n_components,
                covariance_type="diag",
                min_covar=1e-3,
                n_iter=25,
                tol=1e-2,
                random_state=17,
                init_params="mc",
                params="mc",
            )
            model.startprob_ = start
            model.transmat_ = transitions
            model.fit(samples, lengths=lengths)
        models[emotion] = model
    return models


def score_sequences(kind, models, sequences, indices):
    predictions = []
    for index in indices:
        sequence = sequences[index]
        scores = []
        for emotion in CLASSES:
            model = models[emotion]
            if kind == "GMM":
                score = model.score_samples(sequence).mean()
            else:
                score = model.score(sequence) / len(sequence)
            scores.append(score)
        predictions.append(CLASSES[int(np.argmax(scores))])
    return predictions


def choose_component_count(kind, train_indices, y, groups, sequences):
    splits = GroupKFold(n_splits=2)
    results = {}
    for n_components in GENERATIVE_GRID:
        actual, predicted = [], []
        for inner_train, inner_valid in splits.split(
            train_indices, y[train_indices], groups[train_indices]
        ):
            fit_indices = train_indices[inner_train]
            valid_indices = train_indices[inner_valid]
            models = fit_class_models(kind, fit_indices, y, sequences, n_components)
            actual.extend(y[valid_indices])
            predicted.extend(score_sequences(kind, models, sequences, valid_indices))
        results[n_components] = f1_score(actual, predicted, labels=CLASSES, average="macro")
    selected = max(results, key=results.get)
    return selected, results


def run_generative(kind, y, groups, sequences, outer_splits):
    predictions = np.empty(len(y), dtype=object)
    fold_records = []
    fit_diagnostics = []
    started = time.perf_counter()
    for fold, (train_indices, test_indices) in enumerate(outer_splits, start=1):
        selected, inner_scores = choose_component_count(
            kind, train_indices, y, groups, sequences
        )
        models = fit_class_models(kind, train_indices, y, sequences, selected)
        predictions[test_indices] = score_sequences(kind, models, sequences, test_indices)
        if kind == "HMM":
            for emotion, model in models.items():
                history = list(model.monitor_.history)
                fit_diagnostics.append({
                    "fold": fold,
                    "emotion": emotion,
                    "states": selected,
                    "converged_by_tolerance": (history[-1] - history[-2] < model.tol) if len(history) > 1 else False,
                    "hit_iteration_limit": model.monitor_.iter >= model.n_iter,
                    "iterations": model.monitor_.iter,
                    "last_logprob_delta": history[-1] - history[-2] if len(history) > 1 else np.nan,
                })
        fold_records.append({
            "model": kind,
            "fold": fold,
            "selected_components_or_states": selected,
            "inner_macro_f1": json.dumps(inner_scores, sort_keys=True),
            "train_actors": len(np.unique(groups[train_indices])),
            "test_actors": len(np.unique(groups[test_indices])),
        })
        print(f"model={kind} | fold={fold}/5 | selected={selected} | inner_macro_f1={inner_scores}", flush=True)
    return predictions, fold_records, fit_diagnostics, time.perf_counter() - started


def run_static(model_name, X, y, outer_splits):
    predictions = np.empty(len(y), dtype=object)
    started = time.perf_counter()
    for fold, (train_indices, test_indices) in enumerate(outer_splits, start=1):
        if model_name == "SVM pitch-energy":
            model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"))
        else:
            model = RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=17,
                n_jobs=-1,
            )
        model.fit(X[train_indices], y[train_indices])
        predictions[test_indices] = model.predict(X[test_indices])
        print(f"model={model_name} | fold={fold}/5 | done", flush=True)
    return predictions, time.perf_counter() - started


def save_results(name, y, predictions, elapsed, fold_records=None):
    metrics = {
        "model": name,
        "n_files": len(y),
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(y, predictions, labels=CLASSES, average="macro"),
        "elapsed_seconds": elapsed,
    }
    matrix = confusion_matrix(y, predictions, labels=CLASSES)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).rename_axis("actual").to_csv(
        OUT_DIR / f"confusion_{name.lower().replace(' ', '_').replace('-', '_')}.csv"
    )
    pd.DataFrame({"actual": y, "predicted": predictions}).to_csv(
        OUT_DIR / f"predictions_{name.lower().replace(' ', '_').replace('-', '_')}.csv",
        index=False,
    )
    if fold_records:
        pd.DataFrame(fold_records).to_csv(OUT_DIR / f"folds_{name.lower()}.csv", index=False)
    return metrics



def save_diagnostic_summaries(y, groups, outer_splits):
    fold_ids = np.empty(len(y), dtype=int)
    for fold, (_, test_indices) in enumerate(outer_splits, start=1):
        fold_ids[test_indices] = fold
    class_rows = []
    fold_rows = []
    for name in ["GMM", "HMM", "SVM pitch-energy", "RF pitch-energy"]:
        key = name.lower().replace(" ", "_").replace("-", "_")
        predictions = pd.read_csv(OUT_DIR / f"predictions_{key}.csv")["predicted"].to_numpy()
        precision, recall, f1, support = precision_recall_fscore_support(
            y, predictions, labels=CLASSES, zero_division=0
        )
        for emotion, p, r, score, n in zip(CLASSES, precision, recall, f1, support):
            class_rows.append({"model": name, "emotion": emotion, "precision": p,
                               "recall": r, "f1": score, "support": n})
        for fold in range(1, len(outer_splits) + 1):
            mask = fold_ids == fold
            fold_rows.append({
                "model": name,
                "fold": fold,
                "n_test": int(mask.sum()),
                "accuracy": accuracy_score(y[mask], predictions[mask]),
                "macro_f1": f1_score(y[mask], predictions[mask], labels=CLASSES,
                                      average="macro"),
            })
    pd.DataFrame(class_rows).to_csv(OUT_DIR / "class_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "fold_metrics.csv", index=False)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="hmmlearn")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(META_PATH)
    features = pd.read_csv(FEATURE_PATH)
    frame_data = np.load(FRAME_PATH)
    data = metadata.merge(features, on=["file", "actor_id", "emotion", "intensity", "is_duplicate"],
                          validate="one_to_one")
    data = data.loc[data["is_duplicate"] == 0].reset_index(drop=True)
    y = data["emotion"].to_numpy()
    groups = data["actor_id"].to_numpy()
    X = data[PITCH_ENERGY_FEATURES].to_numpy(dtype=float)
    sequences = [frame_data[Path(file).stem] for file in data["file"]]
    if not np.isfinite(X).all() or any(not np.isfinite(sequence).all() for sequence in sequences):
        raise ValueError("Fitur mengandung nilai non-finite")
    if set(y) != set(CLASSES):
        raise ValueError(f"Kelas tidak sesuai: {sorted(set(y))}")

    outer_splits = list(GroupKFold(n_splits=5).split(X, y, groups))
    metrics = []
    for kind in ["GMM", "HMM"]:
        predictions, folds, diagnostics, elapsed = run_generative(kind, y, groups, sequences, outer_splits)
        metrics.append(save_results(kind, y, predictions, elapsed, folds))
        if kind == "HMM":
            pd.DataFrame(diagnostics).to_csv(OUT_DIR / "hmm_fit_diagnostics.csv", index=False)
    for name in ["SVM pitch-energy", "RF pitch-energy"]:
        predictions, elapsed = run_static(name, X, y, outer_splits)
        metrics.append(save_results(name, y, predictions, elapsed))

    result = pd.DataFrame(metrics)
    result.to_csv(OUT_DIR / "metrics.csv", index=False)
    print("\n" + result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\noutputs={OUT_DIR}")
    print(f"features={PITCH_ENERGY_FEATURES}")
    print(f"class_counts={data['emotion'].value_counts().to_dict()}")
    print(f"groups={data['actor_id'].nunique()} actors | split=GroupKFold(5)")
    save_diagnostic_summaries(y, groups, outer_splits)


if __name__ == "__main__":
    main()
