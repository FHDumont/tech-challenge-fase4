"""Monta a rede LSTM em Keras e compila com otimizador e função de perda, pronta para o treino."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


# Função build_lstm_model — Sequential LSTM chamada em stock_lstm.train.main.
def build_lstm_model(
    lookback: int, units_lstm: int = 64, dropout: float = 0.2
) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(lookback, 1)),
            layers.LSTM(units_lstm, return_sequences=True),
            layers.Dropout(dropout),
            layers.LSTM(units_lstm // 2, return_sequences=False),
            layers.Dropout(dropout),
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="lstm_stock_close",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model
