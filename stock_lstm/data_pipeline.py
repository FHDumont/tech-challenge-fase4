"""Baixa preços com yfinance, prepara fechamentos, janelas para a LSTM e divide treino, validação e teste no tempo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


# função download_prices — download intervalo [start, end] via yfinance.
def download_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    df = yf.download(
        symbol, start=start_date, end=end_date, progress=False, auto_adjust=True
    )
    if df.empty:
        raise ValueError(
            f"Nenhum dado retornado para {symbol} entre {start_date} e {end_date}."
        )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df


# função fetch_recent_closes_yfinance — usada pela API GET /predict/latest (api.main).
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
    return closes


# função extract_close_series — coluna Close para o pipeline de treino.
def extract_close_series(df: pd.DataFrame) -> np.ndarray:
    if "Close" not in df.columns:
        raise KeyError("Coluna 'Close' não encontrada no DataFrame.")
    return df["Close"].astype(float).values.reshape(-1, 1)


# função build_sequences — janelas deslizantes (lookback → próximo dia).
def build_sequences(scaled: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for i in range(lookback, len(scaled)):
        x.append(scaled[i - lookback : i, 0])
        y.append(scaled[i, 0])
    x_arr = np.array(x, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    x_arr = x_arr.reshape((x_arr.shape[0], x_arr.shape[1], 1))
    return x_arr, y_arr


# função train_val_test_split — divisão 70% / 15% / 15% no tempo.
def train_val_test_split(
    x: np.ndarray, y: np.ndarray, train_ratio: float = 0.7, val_ratio: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    i_train = int(n * train_ratio)
    i_val = int(n * (train_ratio + val_ratio))
    return (
        x[:i_train],
        y[:i_train],
        x[i_train:i_val],
        y[i_train:i_val],
        x[i_val:],
        y[i_val:],
    )


# função fit_scaler — MinMaxScaler alinhado ao treino e à inferência.
def fit_scaler(close: np.ndarray) -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(close)
    return scaler
