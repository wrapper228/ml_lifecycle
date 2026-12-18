import argparse
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _request(base: str, path: str, payload=None) -> tuple[int, dict, str | None]:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = Request(f"{base.rstrip('/')}{path}", data=data, headers=headers)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response), response.headers.get("x-request-id")
    except HTTPError as response:
        with response:
            return response.code, json.load(response), response.headers.get("x-request-id")


def smoke(base: str, expect_version: str) -> dict:
    status, health, _ = _request(base, "/health")
    if status != 200 or health.get("status") != "ready":
        raise ValueError("Service is not ready")
    status, version, _ = _request(base, "/version")
    if status != 200 or not isinstance(version, dict) or version.get("model_version") != expect_version:
        raise ValueError("Unexpected active release")

    requests = []
    for price in (19.99, 30.0, 45.0):
        body = {"price": price, "rrp": 49.99, "color_code": "1000", "size_code": "40", "product_group": "3.0"}
        status, prediction, header_id = _request(base, "/predict", body)
        if status != 200 or prediction["model_version"] != expect_version or prediction["request_id"] != header_id:
            raise ValueError("Unexpected prediction response")
        probability = prediction["return_probability"]
        if not 0 <= probability <= 1 or prediction["predicted_return"] is not (probability >= 0.5):
            raise ValueError("Invalid prediction values")
        requests.append({"status": status, **prediction})

    status, invalid, header_id = _request(base, "/predict", {})
    if status != 422 or invalid.get("request_id") != header_id:
        raise ValueError("Empty request was not rejected as expected")
    requests.append({"status": status, "request_id": header_id})
    return {"passed": True, "version": version, "requests": requests}


def summarize(path: Path) -> dict:
    by_version = defaultdict(lambda: deque(maxlen=100))
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("event") == "request" and row.get("route") == "/predict":
                by_version[row["model_version"] or "unavailable"].append(row)

    versions = {}
    for version, records in by_version.items():
        size = len(records)
        latency = sorted(row["elapsed_ms"] for row in records)
        p95 = latency[math.ceil(0.95 * size) - 1]
        count_4xx = sum(400 <= row["status"] < 500 for row in records)
        count_5xx = sum(row["status"] >= 500 for row in records)
        versions[version] = {
            "requests": size, "p95_ms": p95, "4xx": count_4xx, "5xx": count_5xx,
            "error_rate_5xx": count_5xx / size,
            "max_input_bytes_observed": max(row["input_bytes"] for row in records),
            "alert": size == 100 and (p95 > 100 or count_5xx > 1),
        }
    return {"window_per_version": 100, "versions": versions}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a release or summarize its request logs.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    check = subcommands.add_parser("smoke")
    check.add_argument("--url", default="http://127.0.0.1:8000")
    check.add_argument("--expect-version", required=True)
    summary = subcommands.add_parser("summarize")
    summary.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = smoke(args.url, args.expect_version) if args.command == "smoke" else summarize(args.log)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (URLError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
