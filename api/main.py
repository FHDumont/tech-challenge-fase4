"""Aplicação FastAPI que recebe histórico de fechamentos, chama o modelo LSTM e expõe métricas para monitoramento."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException, Query
from prometheus_client import Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from stock_lstm.data_pipeline import fetch_recent_closes_yfinance
from stock_lstm.inference import StockLSTMPredictor

# Histogram Prometheus — observado nas rotas de predição (inferência LSTM).
PREDICT_SECONDS = Histogram(
    "stock_lstm_prediction_seconds",
    "Seconds spent in LSTM inference (excluding HTTP serialization)",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

# instância FastAPI `app` — documentação em /docs, métricas em /metrics.
app = FastAPI(
    title="Stock LSTM — Tech Challenge Fase 4",
    description="REST API for closing-price prediction using an offline-trained LSTM model.",
    version="1.0.0",
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")

_predictor: StockLSTMPredictor | None = None


# função get_predictor — singleton lazy da classe StockLSTMPredictor.
def get_predictor() -> StockLSTMPredictor:
    global _predictor
    if _predictor is None:
        _predictor = StockLSTMPredictor()
    return _predictor


# função _predictor_or_503 — HTTP 503 se faltar artefatos em data/.
def _predictor_or_503() -> StockLSTMPredictor:
    try:
        return get_predictor()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


# modelo Pydantic PredictRequest — corpo JSON do POST /predict.
class PredictRequest(BaseModel):
    historical_closes: list[float] = Field(
        ...,
        description="Time series of closing prices (chronological order, oldest first).",
        min_length=1,
    )
    steps: int = Field(
        1, ge=1, le=30, description="Number of future steps (autoregressive)."
    )


class PredictResponse(BaseModel):
    predictions: list[float] = Field(
        ...,
        description="Predicted closing prices in real units (inverse-transformed).",
    )
    lookback_required: int = Field(
        ...,
        description="Minimum number of historical closes required by the trained model.",
    )
    symbol_trained: str = Field(
        ...,
        description="Ticker symbol the model was trained on.",
    )


class PredictLatestResponse(PredictResponse):
    """Same payload as POST /predict; input series was fetched from Yahoo Finance."""

    data_source: str = Field(
        "yfinance",
        description="Source used for closing prices (last N sessions for the trained ticker).",
    )


# rota GET /health — checagem de disponibilidade do serviço.
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# rota POST /predict — chama StockLSTMPredictor.predict_next.
@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    pred = _predictor_or_503()

    t0 = time.perf_counter()
    try:
        out = pred.predict_next(body.historical_closes, steps=body.steps)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    finally:
        PREDICT_SECONDS.observe(time.perf_counter() - t0)

    return PredictResponse(
        predictions=out,
        lookback_required=pred.lookback,
        symbol_trained=pred.symbol,
    )


# rota GET /predict/latest — fetch_recent_closes_yfinance + predict_next.
@app.get("/predict/latest", response_model=PredictLatestResponse)
def predict_latest(
    steps: int = Query(
        1, ge=1, le=30, description="Number of future steps (autoregressive)."
    ),
) -> PredictLatestResponse:
    """
    Fetches the last `lookback` closes for the ticker in `training_config.json` from Yahoo Finance
    and runs the same inference path as `POST /predict` — the price list is not sent in the request.
    """
    pred = _predictor_or_503()

    t0 = time.perf_counter()
    try:
        closes = fetch_recent_closes_yfinance(pred.symbol, pred.lookback)
        out = pred.predict_next(closes, steps=steps)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    finally:
        PREDICT_SECONDS.observe(time.perf_counter() - t0)

    return PredictLatestResponse(
        predictions=out,
        lookback_required=pred.lookback,
        symbol_trained=pred.symbol,
        data_source="yfinance",
    )
