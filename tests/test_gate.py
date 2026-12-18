from pathlib import Path

import pytest

from return_risk.files import read_json
from return_risk.gate import release_decision


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_candidate_can_pass_and_regression_is_blocked():
    assert release_decision(read_json(FIXTURES / "gate-pass.json"), "candidate")["passed"]
    decision = release_decision(read_json(FIXTURES / "gate-block.json"), "candidate")
    assert not decision["passed"]
    assert decision["reasons"] == ["candidate F1 gain is below 0.01"]


def test_thresholds_are_inclusive():
    report = read_json(FIXTURES / "gate-pass.json")
    report["models"]["baseline"]["f1"] = 0.70
    report["models"]["candidate"]["f1"] = 0.71
    assert release_decision(report, "baseline")["passed"]
    assert release_decision(report, "candidate")["passed"]


def test_candidate_requires_valid_rollback_and_contract():
    report = read_json(FIXTURES / "gate-pass.json")
    report["models"]["baseline"]["contract_passed"] = False
    report["models"]["candidate"]["contract_passed"] = False
    decision = release_decision(report, "candidate")
    assert not decision["passed"]
    assert len(decision["reasons"]) == 2


def test_missing_or_invalid_metric_is_never_accepted():
    report = read_json(FIXTURES / "gate-pass.json")
    report["models"]["candidate"]["f1"] = float("nan")
    with pytest.raises(ValueError, match="F1 must be in"):
        release_decision(report, "candidate")
    with pytest.raises(KeyError, match="models"):
        release_decision({}, "candidate")
