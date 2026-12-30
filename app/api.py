"""Run with: uvicorn app.api:app --port 8000"""
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from sentiment.config import Config, load_config
from sentiment.predict import Predictor

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class TextIn(BaseModel):
    text: Text


class BatchIn(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow the name "model_version"

    label: str
    confidence: float
    uncertain: bool
    scores: dict[str, float]
    model_version: str


class BatchOut(BaseModel):
    results: list[Prediction]


def create_app(cfg: Config | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load once at startup, so a missing model stops the server instead of failing requests.
        app.state.predictor = Predictor((cfg or load_config()).artifact_dir)
        yield

    app = FastAPI(title="Tweet sentiment API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "model_version": request.app.state.predictor.metadata["version"]}

    @app.get("/model-info")
    def model_info(request: Request) -> dict:
        predictor = request.app.state.predictor
        return {**predictor.metadata, "test_metrics": predictor.metrics}

    @app.post("/predict", response_model=Prediction)
    def predict(body: TextIn, request: Request):
        return request.app.state.predictor.predict([body.text])[0]

    @app.post("/predict/batch", response_model=BatchOut)
    def predict_batch(body: BatchIn, request: Request):
        return {"results": request.app.state.predictor.predict(body.texts)}

    return app


app = create_app()
