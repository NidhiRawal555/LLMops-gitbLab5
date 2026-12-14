"""FastAPI application for the LLM inference service."""

from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .metrics import get_metrics, record_latency, record_request
from .service import generate_response

app = FastAPI(title="LLMOps Assignment 3")


class PredictionRequest(BaseModel):
    """Request body for model inference."""

    text: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    started_at = perf_counter()
    record_request()
    try:
        return generate_response(request.text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        record_latency(perf_counter() - started_at)


@app.get("/metrics")
def metrics():
    return get_metrics()
