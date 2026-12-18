import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import DATA_VERSION, EVAL_VERSION, SAMPLE_MODULUS, SEED, TEST_END, TEST_START, TRAIN_START, load_contract, load_sample
from .features import CLASS_THRESHOLD, FEATURE_VERSION
from .files import file_sha256, read_json, verify_sha256, write_json
from .gate import ROLES, release_decision


ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "eval" / "api_cases.jsonl"
REGISTRY_NAME = "return-risk"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
STEPS = ("prepare", "evaluate", "validate", "publish")
BLOCKED = 3


@dataclass(frozen=True)
class Run:
    run_id: str
    work_root: Path
    dataset: Path
    target: str

    @property
    def directory(self) -> Path:
        return self.work_root / self.run_id


def provenance() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    sources = [
        *ROOT.glob("return_risk/*.py"), *ROOT.glob("dags/*.py"), *ROOT.glob("requirements*.txt"),
    ]
    digest = hashlib.sha256()
    for path in sorted(sources):
        digest.update(f"{path.relative_to(ROOT).as_posix()}:{file_sha256(path)}\n".encode())
    environment = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "threadpoolctl", "pydantic", "mlflow"):
        environment[package] = version(package)
    return {
        "git_commit": commit,
        "source_sha256": digest.hexdigest(),
        "feature_version": FEATURE_VERSION,
        "data_version": DATA_VERSION,
        "evaluation_version": EVAL_VERSION,
        "contract_sha256": file_sha256(CONTRACT),
        "seed": SEED,
        "environment": environment,
        "sampling": f"first 8 bytes of SHA-256(orderID) modulo {SAMPLE_MODULUS} equals 0",
        "train_period": [TRAIN_START.isoformat(), TEST_START.isoformat()],
        "test_period": [TEST_START.isoformat(), TEST_END.isoformat()],
        "command": "python -m return_risk.pipeline run --run-id <id> --target <role>",
    }


def event(step: str, **fields) -> None:
    print(json.dumps({"step": step, **fields}, ensure_ascii=False), flush=True)


def prepare(run: Run) -> None:
    path = run.directory / "prepared.json"
    initial = run.dataset.stat()
    dataset_sha = file_sha256(run.dataset)
    lineage = {**provenance(), "dataset_sha256": dataset_sha}
    if path.exists():
        if read_json(path)["lineage"] != lineage:
            raise ValueError("Run inputs changed. Use a new --run-id")
        event("prepare", reused=True, path=str(path))
        return

    sample = load_sample(run.dataset)
    after = run.dataset.stat()
    if (initial.st_size, initial.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Source data changed during prepare")
    write_json(path, {"lineage": lineage, "rows": sample})
    event("prepare", path=str(path), train=len(sample["train"]), test=len(sample["test"]), rejected=sample["rejected_rows"])


def evaluate(run: Run) -> None:
    import mlflow

    from .training import train_and_evaluate

    prepared_path = run.directory / "prepared.json"
    prepared = read_json(prepared_path)
    lineage = prepared["lineage"]
    if lineage != {**provenance(), "dataset_sha256": lineage["dataset_sha256"]}:
        raise ValueError("Prepared data was produced with different code, eval or dependencies. Use a new --run-id")
    prepared_sha = file_sha256(prepared_path)
    contract = load_contract(CONTRACT)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    model_reports = {}
    for role in ROLES:
        directory = run.directory / f"evaluation-{role}"
        if directory.exists():
            result = read_json(directory / "evaluation.json")
            if result["prepared_sha256"] != prepared_sha:
                raise ValueError("Cached evaluation input changed. Use a new --run-id")
            verify_sha256(directory / "model" / "model.pkl", result["model_sha256"])
            event("evaluate", role=role, run_id=result["run_id"], reused=True)
        else:
            tags = {
                "pipeline_run_id": run.run_id,
                "model_role": role,
                "git_commit": lineage["git_commit"],
                "source_sha256": lineage["source_sha256"],
                "dataset_sha256": lineage["dataset_sha256"],
                "feature_version": FEATURE_VERSION,
                "evaluation_version": EVAL_VERSION,
                "contract_sha256": lineage["contract_sha256"],
                "prepared_sha256": prepared_sha,
            }
            with TemporaryDirectory(dir=run.directory) as temporary:
                staging = Path(temporary) / "completed"
                staging.mkdir()
                result = train_and_evaluate(role, prepared, contract, staging, tags)
                staging.rename(directory)
            event("evaluate", role=role, run_id=result["run_id"], f1=result["f1"])
        model_reports[role] = result

    write_json(run.directory / "evaluation.json", {
        "lineage": lineage,
        "prepared_sha256": prepared_sha,
        "models": model_reports,
    })


def _verified_evaluation(run: Run) -> tuple[dict, str]:
    report_path = run.directory / "evaluation.json"
    report = read_json(report_path)
    if report["lineage"]["feature_version"] != FEATURE_VERSION:
        raise ValueError("Unsupported feature version in evaluation")
    verify_sha256(run.directory / "prepared.json", report["prepared_sha256"])
    for role in ROLES:
        role_report = read_json(run.directory / f"evaluation-{role}" / "evaluation.json")
        if role_report != report["models"][role] or role_report["prepared_sha256"] != report["prepared_sha256"]:
            raise ValueError("Evaluation is inconsistent with the saved model reports")
    return report, file_sha256(report_path)


def validate(run: Run) -> bool:
    report, report_sha = _verified_evaluation(run)
    decision = release_decision(report, run.target)
    decision["evaluation_sha256"] = report_sha
    write_json(run.directory / f"validation-{run.target}.json", decision)
    event("validate", **decision)
    return decision["passed"]


def _registry_version(model: dict):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()
    source_run = model["run_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", source_run):
        raise ValueError("Invalid MLflow run ID")
    matches = [
        entry for entry in client.search_model_versions(f"run_id = '{source_run}'")
        if entry.name == REGISTRY_NAME
    ]
    entry = min(matches, key=lambda item: int(item.version)) if matches else mlflow.register_model(
        model["model_uri"], REGISTRY_NAME,
    )
    if entry.status != "READY" or entry.run_id != source_run:
        raise ValueError("Registry version is not ready or lacks the expected run lineage")
    return entry


def _publish_model(run: Run, report: dict, target: str, report_sha: str) -> dict:
    model = report["models"][target]
    source = run.directory / f"evaluation-{target}" / "model" / "model.pkl"
    verify_sha256(source, model["model_sha256"])
    release_dir = run.directory / "releases" / target
    if release_dir.exists():
        manifest = read_json(release_dir / "release.json")
        if (manifest["run_id"], manifest["evaluation_sha256"], manifest["model_sha256"]) != (
            model["run_id"], report_sha, model["model_sha256"],
        ):
            raise ValueError("Published release conflicts with current evaluation. Use a new --run-id")
        verify_sha256(release_dir / "model.pkl", model["model_sha256"])
        event("publish", role=target, path=str(release_dir), reused=True)
        return manifest

    entry = _registry_version(model)
    manifest = {
        "model_version": f"{REGISTRY_NAME}:{entry.version}",
        "registry_version": str(entry.version),
        "registry_uri": f"models:/{REGISTRY_NAME}/{entry.version}",
        "role": target,
        "run_id": model["run_id"],
        "feature_version": FEATURE_VERSION,
        "classification_threshold": CLASS_THRESHOLD,
        "model_sha256": model["model_sha256"],
        "evaluation_sha256": report_sha,
        "lineage": report["lineage"],
    }
    release_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=release_dir.parent) as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        shutil.copyfile(source, staging / "model.pkl")
        verify_sha256(staging / "model.pkl", model["model_sha256"])
        write_json(staging / "release.json", manifest)
        # Only release files need to be readable by the non-root container user.
        for path in (staging / "model.pkl", staging / "release.json"):
            path.chmod(0o644)
        staging.chmod(0o755)
        staging.rename(release_dir)
    event("publish", role=target, path=str(release_dir), model_version=manifest["model_version"])
    return manifest


def publish(run: Run) -> bool:
    report, report_sha = _verified_evaluation(run)
    checked = read_json(run.directory / f"validation-{run.target}.json")
    decision = {**release_decision(report, run.target), "evaluation_sha256": report_sha}
    if checked != decision:
        raise ValueError("Evaluation or policy changed after validation")
    if not decision["passed"]:
        event("publish", blocked=True, reasons=decision["reasons"])
        return False

    if run.target == "candidate":
        _publish_model(run, report, "baseline", report_sha)
    _publish_model(run, report, run.target, report_sha)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare, evaluate, validate and publish return risk models.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", *STEPS):
        command = commands.add_parser(name)
        command.add_argument("--run-id", required=True)
        command.add_argument("--target", choices=ROLES, default="candidate")
        command.add_argument("--data", type=Path, default=os.getenv("RETURN_RISK_DATA") or ".local/input/orders_train.txt")
        command.add_argument("--work-dir", type=Path, default=os.getenv("RETURN_RISK_WORK_DIR") or ".local/runs")
    gate = commands.add_parser("gate", help="Check a report without training or connecting to MLflow")
    gate.add_argument("--report", type=Path, required=True)
    gate.add_argument("--target", choices=ROLES, default="candidate")
    args = parser.parse_args()

    try:
        if args.command == "gate":
            decision = release_decision(read_json(args.report), args.target)
            event("gate", **decision)
            return 0 if decision["passed"] else BLOCKED

        from filelock import FileLock

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_id):
            raise ValueError("Run ID must be 1–64 ASCII letters, digits, underscores or dashes")
        run = Run(args.run_id, args.work_dir, args.data, args.target)
        run.directory.mkdir(parents=True, exist_ok=True)
        actions = {"prepare": prepare, "evaluate": evaluate, "validate": validate, "publish": publish}
        with FileLock(str(run.directory / ".lock"), timeout=5):
            for name in STEPS if args.command == "run" else (args.command,):
                if actions[name](run) is False:
                    return BLOCKED
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
