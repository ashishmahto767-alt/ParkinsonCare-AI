"""Evaluate and train an educational Parkinsons voice-classification model."""

import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset" / "parkinsons.data"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "parkinson_model.pkl"
DATASET_SOURCE = "https://archive.ics.uci.edu/dataset/174/parkinsons"
DEFAULT_FOLDS = 5
RANDOM_STATE = 42
VOICE_MODEL_FEATURES = ["MDVP:Fo(Hz)", "MDVP:Jitter(%)", "MDVP:Shimmer"]


def load_dataset(dataset_path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Run `python dataset/download_dataset.py` first."
        )

    frame = pd.read_csv(dataset_path)
    required_columns = {"name", "status"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if frame.empty:
        raise ValueError("Dataset contains no records.")

    identifiers = frame["name"].astype("string").str.strip()
    target = pd.to_numeric(frame["status"], errors="raise").astype(int)
    if not target.isin([0, 1]).all() or target.nunique() != 2:
        raise ValueError("The status column must contain both labels 0 and 1.")

    groups = identifiers.str.extract(r"^(?P<subject>.+_S\d+)_\d+$")["subject"]
    if groups.isna().any():
        raise ValueError(
            "Could not derive participant IDs from every `name` value. "
            "Expected UCI recording names such as phon_R01_S01_1."
        )

    labels_per_subject = pd.DataFrame(
        {"subject": groups, "status": target}
    ).groupby("subject")["status"].nunique()
    if (labels_per_subject != 1).any():
        raise ValueError("A participant has inconsistent status labels.")

    features = frame.drop(columns=["name", "status"]).apply(
        pd.to_numeric, errors="raise"
    )
    if features.empty:
        raise ValueError("Dataset contains no model features.")
    if features.isna().any().any():
        raise ValueError("Model features contain missing values.")
    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError("Model features contain non-finite values.")

    groups_per_class = (
        pd.DataFrame({"subject": groups, "status": target})
        .drop_duplicates("subject")
        .groupby("status")["subject"]
        .nunique()
    )
    if groups_per_class.min() < DEFAULT_FOLDS:
        raise ValueError(
            f"At least {DEFAULT_FOLDS} participants per class are needed "
            "for the configured grouped cross-validation."
        )

    return features, target, groups


def make_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate_by_participant(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    folds: int,
) -> dict[str, object]:
    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    out_of_fold_predictions = np.zeros(len(target), dtype=np.int64)
    validation_seen = np.zeros(len(target), dtype=bool)

    for train_indices, validation_indices in splitter.split(
        features, target, groups
    ):
        model = make_model()
        model.fit(features.iloc[train_indices], target.iloc[train_indices])
        out_of_fold_predictions[validation_indices] = model.predict(
            features.iloc[validation_indices]
        )
        validation_seen[validation_indices] = True

    if not validation_seen.all():
        raise RuntimeError("Cross-validation did not evaluate every recording.")

    participant_results = pd.DataFrame(
        {
            "subject": groups.to_numpy(),
            "actual": target.to_numpy(),
            "predicted": out_of_fold_predictions,
        }
    ).groupby("subject", sort=False).agg(
        actual=("actual", "first"),
        predicted=("predicted", lambda values: int(values.mean() >= 0.5)),
    )
    actual = participant_results["actual"]
    predicted = participant_results["predicted"]

    return {
        "evaluation": "StratifiedGroupKFold; participant-level majority vote",
        "folds": folds,
        "participants": int(len(participant_results)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).tolist(),
    }


def train(
    dataset_path: Path = DEFAULT_DATASET,
    output_path: Path = DEFAULT_OUTPUT,
    folds: int = DEFAULT_FOLDS,
) -> dict[str, object]:
    if folds < 2:
        raise ValueError("The number of cross-validation folds must be at least 2.")

    features, target, groups = load_dataset(dataset_path)
    evaluation = evaluate_by_participant(features, target, groups, folds)
    voice_features = features.loc[:, VOICE_MODEL_FEATURES]
    voice_evaluation = evaluate_by_participant(
        voice_features, target, groups, folds
    )

    final_model = make_model()
    final_model.fit(features, target)
    voice_model = make_model()
    voice_model.fit(voice_features, target)
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    bundle = {
        "model": final_model,
        "feature_columns": features.columns.tolist(),
        "target_column": "status",
        "target_labels": {0: "healthy control", 1: "Parkinson's"},
        "dataset_source": DATASET_SOURCE,
        "dataset_sha256": dataset_sha256,
        "training_recordings": int(len(features)),
        "training_participants": int(groups.nunique()),
        "participant_group_rule": "remove final recording number from name",
        "evaluation": evaluation,
        "educational_use_only": True,
        "voice_model": {
            "model": voice_model,
            "feature_columns": VOICE_MODEL_FEATURES,
            "dataset_source": DATASET_SOURCE,
            "dataset_sha256": dataset_sha256,
            "evaluation": voice_evaluation,
            "educational_use_only": True,
            "feature_note": (
                "Experimental three-feature subset. WAV-derived jitter and "
                "shimmer are estimates and have not been validated against "
                "the UCI/Praat feature extraction pipeline."
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)

    print("Participant-separated cross-validation (educational dataset only):")
    print(f"  Participants evaluated: {evaluation['participants']}")
    print(f"  Accuracy:          {evaluation['accuracy']:.3f}")
    print(f"  Balanced accuracy: {evaluation['balanced_accuracy']:.3f}")
    print(f"  Precision:         {evaluation['precision']:.3f}")
    print(f"  Recall:            {evaluation['recall']:.3f}")
    print(f"  F1:                {evaluation['f1']:.3f}")
    print("Three-feature voice subset (educational and not audio-validated):")
    print(
        "  Participant-grouped balanced accuracy: "
        f"{voice_evaluation['balanced_accuracy']:.3f}"
    )
    print("  Confusion matrix [true 0/1, predicted 0/1]:")
    for row in evaluation["confusion_matrix"]:
        print(f"    {row}")
    print(f"Trained model saved to: {output_path}")
    print("These dataset metrics are not clinical validation or a diagnosis.")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Path to parkinsons.data (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Model output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=DEFAULT_FOLDS,
        help=f"Participant-separated CV folds (default: {DEFAULT_FOLDS})",
    )
    args = parser.parse_args()
    train(args.dataset, args.output, args.folds)


if __name__ == "__main__":
    main()
