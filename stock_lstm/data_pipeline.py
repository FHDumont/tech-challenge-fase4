"""Baixa preços com yfinance, prepara fechamentos, janelas para a LSTM e divide treino, validação e teste no tempo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


def download_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    # Chamamos o Yahoo Finance pelo yfinance, como o enunciado sugere, e pedimos o intervalo de datas da nossa análise.
    df = yf.download(
        symbol, start=start_date, end=end_date, progress=False, auto_adjust=True
    )
    if df.empty:
        raise ValueError(
            f"Nenhum dado retornado para {symbol} entre {start_date} e {end_date}."
        )
    # Às vezes o yfinance devolve colunas “empilhadas”; simplificamos para trabalhar com nomes de coluna normais.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df


def fetch_recent_closes_yfinance(symbol: str, lookback: int) -> list[float]:
    """
    Busca no Yahoo Finance os últimos `lookback` fechamentos ajustados (pregões),
    do mais antigo ao mais recente — mesmo tipo de série usada no treino.
    """
    if lookback < 1:
        raise ValueError("lookback deve ser >= 1")
    if lookback > 400:
        period = "max"
    elif lookback > 120:
        period = "2y"
    else:
        period = "1y"
    df = yf.download(symbol, period=period, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"Nenhum dado retornado para {symbol} (yfinance).")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    if "Close" not in df.columns:
        raise KeyError("Coluna 'Close' não encontrada no DataFrame.")
    closes = df["Close"].astype(float).tail(lookback).tolist()
    if len(closes) < lookback:
        raise ValueError(
            f"O Yahoo Finance retornou apenas {len(closes)} pregões; são necessários {lookback}. "
            "Verifique o símbolo ou tente novamente mais tarde."
        )
    # print(closes)
    return closes


def extract_close_series(df: pd.DataFrame) -> np.ndarray:
    # O desafio é prever o fechamento, por isso isolamos só a coluna Close e a deixamos com forma (N, 1) para o scaler.
    if "Close" not in df.columns:
        raise KeyError("Coluna 'Close' não encontrada no DataFrame.")
    return df["Close"].astype(float).values.reshape(-1, 1)


def build_sequences(scaled: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    # Cada exemplo é: olhar para os últimos “lookback” dias normalizados e prever o fechamento do dia seguinte.
    x, y = [], []
    for i in range(lookback, len(scaled)):
        # A entrada é a janela que acaba no dia anterior ao alvo.
        x.append(scaled[i - lookback : i, 0])
        # O alvo é o próximo fechamento, já na escala 0–1.
        y.append(scaled[i, 0])
    x_arr = np.array(x, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    # A LSTM espera tensores tridimensionais: amostras, passos no tempo, e uma feature (só o fechamento).
    x_arr = x_arr.reshape((x_arr.shape[0], x_arr.shape[1], 1))
    return x_arr, y_arr


def train_val_test_split(
    x: np.ndarray, y: np.ndarray, train_ratio: float = 0.7, val_ratio: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Cortamos a série no tempo, sem embaralhar, porque a ordem dos dias importa.
    n = len(x)
    i_train = int(n * train_ratio)
    i_val = int(n * (train_ratio + val_ratio))
    # O primeiro bloco é treino — é aqui que o modelo aprende com o gradiente.
    # O bloco do meio é validação — serve para ajustar hiperparâmetros e para o early stopping.
    # O último bloco é teste — fica de fora do treino até o fim, para uma avaliação mais honesta.
    return (
        x[:i_train],
        y[:i_train],
        x[i_train:i_val],
        y[i_train:i_val],
        x[i_val:],
        y[i_val:],
    )


def fit_scaler(close: np.ndarray) -> MinMaxScaler:
    # Colocamos os preços entre 0 e 1, o que costuma ajudar a rede a treinar; mais tarde repetimos a mesma transformação na API.
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(close)
    return scaler
