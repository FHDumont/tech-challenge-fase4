"""Carrega o modelo treinado e o normalizador e retorna previsões a partir de uma lista de fechamentos históricos."""

from __future__ import annotations

import json

import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras

from stock_lstm.paths import CONFIG_PATH, MODEL_PATH, SCALER_PATH


# classe StockLSTMPredictor — carrega artefatos de stock_lstm.paths (DATA_DIR).
class StockLSTMPredictor:
    # método __init__ — load_model, joblib.load scaler, JSON lookback/symbol.
    def __init__(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Modelo não encontrado em {MODEL_PATH}. Execute o treinamento: python -m stock_lstm.train"
            )
        if not SCALER_PATH.is_file():
            raise FileNotFoundError(f"Scaler não encontrado em {SCALER_PATH}.")
        if not CONFIG_PATH.is_file():
            raise FileNotFoundError(f"Config não encontrado em {CONFIG_PATH}.")

        self.model: keras.Model = tf.keras.models.load_model(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        with CONFIG_PATH.open(encoding="utf-8") as f:
            cfg = json.load(f)
        self.lookback: int = int(cfg["lookback"])
        self.symbol: str = str(cfg.get("symbol", "unknown"))

    # método predict_next — chamado por api.main.predict e predict_latest.
    def predict_next(
        self,
        historical_closes: list[float],
        steps: int = 1,
    ) -> list[float]:
        if steps < 1:
            raise ValueError("steps deve ser >= 1")
        if len(historical_closes) < self.lookback:
            raise ValueError(
                f"São necessários pelo menos {self.lookback} preços de fechamento; recebidos {len(historical_closes)}."
            )

        series = np.array(historical_closes, dtype=np.float64).reshape(-1, 1)
        scaled = self.scaler.transform(series).flatten()

        preds_scaled: list[float] = []
        window = scaled[-self.lookback :].copy()

        for _ in range(steps):
            x = window.reshape(1, self.lookback, 1)
            next_s = float(self.model.predict(x, verbose=0)[0, 0])
            preds_scaled.append(next_s)
            window = np.append(window[1:], next_s)

        inv = self.scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1))
        return [float(v[0]) for v in inv]
