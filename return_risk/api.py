import json
import logging
import math
import os
import pickle
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Protocol
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .features import CLASS_THRESHOLD, FEATURE_COLUMNS, FEATURE_VERSION, PredictionInput, feature_row
from .files import read_json, verify_sha256


MAX_BODY_BYTES = 4096
LOG = logging.getLogger("return_risk.requests")
LOG.setLevel(logging.INFO)
LOG.propagate = False
if not LOG.handlers:
    LOG.addHandler(logging.StreamHandler(sys.stdout))


class Version(BaseModel):
    model_version: str
    registry_version: str
    run_id: str
    feature_version: str


class Prediction(BaseModel):
    return_probability: float
    predicted_return: bool
    model_version: str
    request_id: str


class Predictor(Protocol):
    version: Version

    def predict(self, item: PredictionInput) -> float: ...


class ReleasePredictor:
    def __init__(self, directory: Path):
        manifest = read_json(directory / "release.json")
        self.version = Version.model_validate(manifest)
        if self.version.feature_version != FEATURE_VERSION:
            raise ValueError("Unsupported feature version")
        if manifest["classification_threshold"] != CLASS_THRESHOLD:
            raise ValueError("Unsupported classification threshold")
        model_path = directory / "model.pkl"
        verify_sha256(model_path, manifest["model_sha256"])
        # The release directory is a trusted, read-only deployment input.
        with model_path.open("rb") as handle:
            self.model = pickle.load(handle)
        if list(self.model.classes_) != [0, 1]:
            raise ValueError("Unexpected model classes")

    def predict(self, item: PredictionInput) -> float:
        import pandas as pd

        frame = pd.DataFrame([feature_row(item)], columns=FEATURE_COLUMNS)
        return float(self.model.predict_proba(frame)[0, 1])


class RequestAudit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = perf_counter()
        request_id = uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        path = scope["path"]
        route = path if path in {"/predict", "/health", "/version"} else "other"
        status = 500
        input_bytes = 0

        async def send_with_request_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = [*message.get("headers", []), (b"x-request-id", request_id.encode())]
            await send(message)

        try:
            if route == "/predict" and scope["method"] == "POST":
                payload = bytearray()
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        status = 499
                        return
                    chunk = message.get("body", b"")
                    input_bytes += len(chunk)
                    if input_bytes > MAX_BODY_BYTES:
                        response = JSONResponse(
                            {"error": "Request body exceeds 4096 bytes", "request_id": request_id},
                            status_code=413,
                        )
                        await response(scope, receive, send_with_request_id)
                        return
                    payload.extend(chunk)
                    if not message.get("more_body", False):
                        break

                pending = True

                async def receive_payload():
                    nonlocal pending
                    if pending:
                        pending = False
                        return {"type": "http.request", "body": bytes(payload), "more_body": False}
                    return await receive()

                await self.app(scope, receive_payload, send_with_request_id)
            else:
                await self.app(scope, receive, send_with_request_id)
        finally:
            predictor = scope["app"].state.predictor
            LOG.info(json.dumps({
                "event": "request",
                "request_id": request_id,
                "route": route,
                "status": status,
                "elapsed_ms": round((perf_counter() - start) * 1000, 3),
                "input_bytes": input_bytes,
                "model_version": predictor.version.model_version if predictor else None,
                "predicted_return": state.get("predicted_return"),
            }))


def create_app(predictor: Predictor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor
        release_directory = os.getenv("MODEL_RELEASE_DIR")
        if predictor is None and release_directory:
            try:
                app.state.predictor = ReleasePredictor(Path(release_directory))
            except (OSError, ValueError, KeyError, AttributeError, ImportError, pickle.PickleError, EOFError) as error:
                LOG.error(json.dumps({"event": "release_unavailable", "error_type": type(error).__name__}))
        yield

    app = FastAPI(title="Return risk", version="1", lifespan=lifespan)
    app.state.predictor = None
    app.add_middleware(RequestAudit)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, error: RequestValidationError):
        return JSONResponse({
            "error": "Invalid prediction input. Check the schema at /docs.",
            "request_id": request.state.request_id,
        }, status_code=422)

    @app.get("/health")
    def health():
        is_ready = app.state.predictor is not None
        return JSONResponse({"status": "ready" if is_ready else "unavailable"}, status_code=200 if is_ready else 503)

    @app.get("/version")
    def version() -> Version | None:
        active = app.state.predictor
        return active.version if active is not None else None

    @app.post("/predict", response_model=Prediction, responses={413: {}, 422: {}, 503: {}})
    def predict(item: PredictionInput, request: Request):
        active = app.state.predictor
        request_id = request.state.request_id
        if active is None:
            return JSONResponse({"error": "Model unavailable", "request_id": request_id}, status_code=503)
        try:
            probability = active.predict(item)
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Prediction out of range")
        except Exception as error:
            LOG.error(json.dumps({
                "event": "prediction_error", "request_id": request_id, "error_type": type(error).__name__,
            }))
            return JSONResponse({"error": "Prediction unavailable", "request_id": request_id}, status_code=503)
        predicted_return = probability >= CLASS_THRESHOLD
        request.state.predicted_return = predicted_return
        return Prediction(
            return_probability=probability,
            predicted_return=predicted_return,
            model_version=active.version.model_version,
            request_id=request_id,
        )

    return app


app = create_app()
