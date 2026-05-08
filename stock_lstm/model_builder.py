"""Monta a rede LSTM em Keras e compila com otimizador e função de perda, pronta para o treino."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_lstm_model(lookback: int, units_lstm: int = 64, dropout: float = 0.2) -> keras.Model:
    model = keras.Sequential(
        [
            # A entrada informa à rede quantos dias consecutivos vamos olhar e que só há um número por dia — o fechamento.
            layers.Input(shape=(lookback, 1)),
            # A primeira LSTM percorre a sequência inteira e passa informação para a segunda.
            layers.LSTM(units_lstm, return_sequences=True),
            # O dropout “desliga” neurônios ao acaso durante o treino, o que ajuda a não memorizar demais o treino.
            layers.Dropout(dropout),
            # A segunda LSTM resume tudo num único vetor — já não devolve sequência, só o estado final.
            layers.LSTM(units_lstm // 2, return_sequences=False),
            layers.Dropout(dropout),
            # Camadas densas combinam esse vetor e no fim produzem um único valor: o fechamento previsto, ainda normalizado.
            layers.Dense(32, activation="relu"),
            layers.Dense(1),
        ],
        name="lstm_stock_close",
    )
    # Usamos Adam, que é estável na prática, e erro quadrático médio na perda; o MAE no compile aparece também nas métricas por época.
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model
