"""Funções que calculam MAE, RMSE e MAPE em preço real — usadas na validação e no teste após o treino."""

from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Erro absoluto médio: pense “em média, quanto erramos para mais ou para menos”, na mesma unidade do preço.
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Raiz do erro quadrático médio: puxa mais as previsões muito erradas do que o MAE, por causa do quadrado.
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    # Erro em porcentagem do valor real; o eps no denominador evita divisão por zero se algum preço for quase zero.
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)
