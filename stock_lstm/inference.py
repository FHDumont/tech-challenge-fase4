"""Carrega o modelo treinado e o normalizador e retorna previsões a partir de uma lista de fechamentos históricos."""

from __future__ import annotations

import json

import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras

from stock_lstm.paths import CONFIG_PATH, MODEL_PATH, SCALER_PATH


class StockLSTMPredictor:
    def __init__(self) -> None:
        # Se falta algum dos três arquivos, não dá para reproduzir o treino na predição — por isso falhamos cedo com mensagem clara.
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Modelo não encontrado em {MODEL_PATH}. Execute o treinamento: python -m stock_lstm.train"
            )
        if not SCALER_PATH.is_file():
            raise FileNotFoundError(f"Scaler não encontrado em {SCALER_PATH}.")
        if not CONFIG_PATH.is_file():
            raise FileNotFoundError(f"Config não encontrado em {CONFIG_PATH}.")

        # Carregamos o grafo treinado e o objeto que sabe passar de preço real para [0,1] e voltar.
        self.model: keras.Model = tf.keras.models.load_model(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        with CONFIG_PATH.open(encoding="utf-8") as f:
            cfg = json.load(f)
        # O lookback tem que bater com o treino; a API usa isso para validar quantos pontos o cliente enviou.
        self.lookback: int = int(cfg["lookback"])
        # O símbolo vai só na resposta, para o usuário saber com qual papel o modelo foi treinado.
        self.symbol: str = str(cfg.get("symbol", "unknown"))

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

        # Transformamos a lista numa coluna, aplicamos o mesmo MinMax do treino e ficamos com a série na escala que a rede conhece.
        series = np.array(historical_closes, dtype=np.float64).reshape(-1, 1)
        scaled = self.scaler.transform(series).flatten()

        preds_scaled: list[float] = []
        # Pegamos só os últimos “lookback” dias — é a janela que a LSTM espera ver antes de dar o próximo passo.
        window = scaled[-self.lookback :].copy()

        for _ in range(steps):
            # Cada iteração é um forward na rede; se pedirmos vários passos, vamos encaixando a previsão na janela — é o modo autoregressivo.
            x = window.reshape(1, self.lookback, 1)
            next_s = float(self.model.predict(x, verbose=0)[0, 0])
            preds_scaled.append(next_s)
            window = np.append(window[1:], next_s)

        # Voltamos à escala de mercado para o usuário ver reais ou dólares, não números entre zero e um.
        inv = self.scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1))
        return [float(v[0]) for v in inv]
