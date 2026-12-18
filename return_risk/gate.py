from decimal import Decimal, InvalidOperation


POLICY_VERSION = "release-policy-v1"
MIN_F1 = Decimal("0.70")
MIN_GAIN = Decimal("0.01")
ROLES = ("baseline", "candidate")


def _f1(model_report: dict) -> Decimal:
    value = model_report["f1"]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("F1 must be a number")
    try:
        score = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("Invalid F1") from error
    if not score.is_finite() or not 0 <= score <= 1:
        raise ValueError("F1 must be in [0, 1]")
    return score


def release_decision(report: dict, target: str) -> dict:
    if target not in ROLES:
        raise ValueError(f"Unknown release target: {target}")
    models = report["models"]
    baseline_f1 = _f1(models["baseline"])
    target_f1 = _f1(models[target])
    gain = target_f1 - baseline_f1
    reasons = []
    if target_f1 < MIN_F1:
        reasons.append(f"{target} F1 is below {MIN_F1}")
    if models[target]["contract_passed"] is not True:
        reasons.append(f"{target} failed the input contract checks")
    if target == "candidate":
        if gain < MIN_GAIN:
            reasons.append(f"candidate F1 gain is below {MIN_GAIN}")
        if baseline_f1 < MIN_F1 or models["baseline"]["contract_passed"] is not True:
            reasons.append("baseline is not eligible for rollback")
    return {
        "policy": POLICY_VERSION,
        "target": target,
        "passed": not reasons,
        "f1": float(target_f1),
        "baseline_f1": float(baseline_f1),
        "min_f1": float(MIN_F1),
        "min_gain": float(MIN_GAIN) if target == "candidate" else None,
        "gain": float(gain) if target == "candidate" else None,
        "reasons": reasons,
    }
