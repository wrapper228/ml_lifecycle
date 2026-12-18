from types import SimpleNamespace

import pytest

from return_risk import pipeline
from return_risk.features import FEATURE_VERSION
from return_risk.files import file_sha256, read_json, write_json


@pytest.fixture
def staging_run(tmp_path):
    run = pipeline.Run("test", tmp_path, tmp_path / "unused.csv", "candidate")
    prepared_path = run.directory / "prepared.json"
    write_json(prepared_path, {"fixture": True})
    prepared_sha = file_sha256(prepared_path)
    models = {}
    for role, score in [("baseline", 0.72), ("candidate", 0.74)]:
        directory = run.directory / f"evaluation-{role}"
        model_file = directory / "model" / "model.pkl"
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(f"test artifact for {role}".encode())
        model_report = {
            "f1": score, "contract_passed": True, "run_id": f"test-{role}",
            "model_sha256": file_sha256(model_file), "prepared_sha256": prepared_sha,
        }
        write_json(directory / "evaluation.json", model_report)
        models[role] = model_report
    write_json(run.directory / "evaluation.json", {
        "lineage": {"feature_version": FEATURE_VERSION}, "prepared_sha256": prepared_sha, "models": models,
    })
    return run


def test_candidate_publishes_rollback_baseline_and_repeat_reuses_both(staging_run, monkeypatch):
    registrations = []

    def register(model):
        registrations.append(model["run_id"])
        return SimpleNamespace(version=str(len(registrations)))

    monkeypatch.setattr(pipeline, "_registry_version", register)
    assert pipeline.validate(staging_run)
    assert pipeline.publish(staging_run)
    assert pipeline.publish(staging_run)
    assert registrations == ["test-baseline", "test-candidate"]
    manifest = read_json(staging_run.directory / "releases" / "candidate" / "release.json")
    assert manifest["run_id"] == "test-candidate"
    assert manifest["registry_uri"] == "models:/return-risk/2"


def test_different_report_after_validation_blocks_publish(staging_run):
    assert pipeline.validate(staging_run)
    path = staging_run.directory / "evaluation.json"
    report = read_json(path)
    report["models"]["candidate"]["f1"] = 0.75
    write_json(path, report)
    write_json(staging_run.directory / "evaluation-candidate" / "evaluation.json", report["models"]["candidate"])
    with pytest.raises(ValueError, match="changed after validation"):
        pipeline.publish(staging_run)
    assert not (staging_run.directory / "releases").exists()
