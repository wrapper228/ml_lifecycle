from collections import Counter
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .data import SEED
from .features import (
    CATEGORICAL_FEATURES, CLASS_THRESHOLD, FEATURE_COLUMNS, NUMERIC_FEATURES, PredictionInput, feature_row,
)
from .files import file_sha256, write_json


EXPERIMENT = "return-risk"
ESTIMATORS = {"baseline": "LogisticRegression", "candidate": "MLPClassifier"}


def make_model(role: str) -> Pipeline:
    if role == "baseline":
        estimator = LogisticRegression(C=1.0, max_iter=300, random_state=SEED)
    else:
        estimator = MLPClassifier(hidden_layer_sizes=(25, 25, 25, 25), max_iter=200, random_state=SEED)
    preprocessing = ColumnTransformer([
        ("scaling", StandardScaler(), NUMERIC_FEATURES),
        ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocessing", preprocessing), ("classifier", estimator)])


def feature_frame(records) -> pd.DataFrame:
    return pd.DataFrame(
        [feature_row(PredictionInput.model_validate(record)) for record in records],
        columns=FEATURE_COLUMNS,
    )


def contract_results(model: Pipeline, cases: list[dict]) -> list[dict]:
    results = []
    for case in cases:
        try:
            frame = feature_frame([case["input"]])
        except ValidationError:
            status = 422
        else:
            probability = float(model.predict_proba(frame)[0, 1])
            status = 200 if 0 <= probability <= 1 else 503
        results.append({
            "id": case["id"],
            "category": case["category"],
            "expected_status": case["expected_status"],
            "observed_status": status,
            "passed": status == case["expected_status"],
        })
    return results


def evaluate_cases(rows: list[dict], probabilities, predictions) -> tuple[list[dict], dict]:
    slice_cases = []
    errors = {}
    seen_by_class = Counter()
    for row, probability, predicted in zip(rows, probabilities, predictions, strict=True):
        expected = row["target"]
        predicted = int(predicted)
        item = row["input"]
        retail = item["rrp"]
        category = "no_rrp" if retail is None else ("discount" if retail > item["price"] else "no_discount")
        example = {
            "id": row["id"], "category": category, "input": item, "expected": expected,
            "predicted": predicted, "return_probability": float(probability),
        }
        if seen_by_class[expected] < 6:
            slice_cases.append(example)
            seen_by_class[expected] += 1
        if predicted != expected:
            error_type = "false_positive" if predicted else "false_negative"
            errors.setdefault(error_type, example)
    return slice_cases, errors


def train_and_evaluate(role: str, prepared: dict, cases: list[dict], directory: Path, tags: dict) -> dict:
    train, test = prepared["rows"]["train"], prepared["rows"]["test"]
    x_train = feature_frame(row["input"] for row in train)
    x_test = feature_frame(row["input"] for row in test)
    y_train = [row["target"] for row in train]
    y_test = [row["target"] for row in test]
    model = make_model(role)
    with threadpool_limits(limits=1):
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= CLASS_THRESHOLD).astype(int)
        contract = contract_results(model, cases)

    slice_cases, errors = evaluate_cases(test, probabilities, predictions)
    metrics = {
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
    }
    parameters = model.named_steps["classifier"].get_params(deep=False)
    environment = prepared["lineage"]["environment"]
    requirements = [f"{name}=={environment[name]}" for name in ("mlflow", "scikit-learn", "pandas", "numpy", "scipy")]
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=role, tags=tags) as run:
        run_id = run.info.run_id
        mlflow.log_params({**parameters, "estimator": ESTIMATORS[role], "seed": SEED, "class_threshold": CLASS_THRESHOLD})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.save_model(
            model, directory / "model",
            serialization_format="pickle",
            signature=infer_signature(x_test.head(1), model.predict(x_test.head(1))),
            pip_requirements=requirements,
        )
        result = {
            **metrics,
            "estimator": ESTIMATORS[role],
            "parameters": parameters,
            "run_id": run_id,
            "model_uri": f"runs:/{run_id}/model",
            "model_sha256": file_sha256(directory / "model" / "model.pkl"),
            "prepared_sha256": tags["prepared_sha256"],
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
            "test_size": len(test),
            "contract_passed": all(case["passed"] for case in contract),
            "contract_cases": contract,
            "labeled_cases": slice_cases,
            "errors": errors,
        }
        write_json(directory / "evaluation.json", result)
        mlflow.log_artifacts(str(directory / "model"), artifact_path="model")
        mlflow.log_artifact(str(directory / "evaluation.json"), artifact_path="evaluation")
        mlflow.log_dict(prepared["lineage"], "evaluation/lineage.json")
    return result
