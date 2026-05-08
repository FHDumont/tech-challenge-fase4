"""Ponto de entrada do treino: baixa dados, treina a LSTM, calcula métricas e salva o modelo para a API."""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from stock_lstm.data_pipeline import (
    build_sequences,
    download_prices,
    extract_close_series,
    fit_scaler,
    train_val_test_split,
)
from stock_lstm.experiment_history import (
    find_baseline_for_comparison,
    load_experiment_history,
    print_comparison_vs_previous,
    upsert_completed_run,
)
from stock_lstm.metrics import mae, mape, rmse
from stock_lstm.model_builder import build_lstm_model
from stock_lstm.paths import CONFIG_PATH, DATA_DIR, MODEL_PATH, SCALER_PATH


# função _metrics_on_split — MAE/RMSE/MAPE em validação e teste (chamada dentro de main).
def _metrics_on_split(
    model,
    x: np.ndarray,
    y: np.ndarray,
    scaler,
) -> dict[str, float]:
    """Prevê em escala normalizada, volta ao preço real e devolve MAE, RMSE e MAPE."""
    y_pred_s = model.predict(x, verbose=0).flatten()
    y_true_inv = scaler.inverse_transform(y.reshape(-1, 1)).flatten()
    y_pred_inv = scaler.inverse_transform(y_pred_s.reshape(-1, 1)).flatten()
    return {
        "mae": mae(y_true_inv, y_pred_inv),
        "rmse": rmse(y_true_inv, y_pred_inv),
        "mape": mape(y_true_inv, y_pred_inv),
    }


# função parse_args — hiperparâmetros na linha de comando (--symbol, --lookback, etc.).
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treino LSTM — Tech Challenge Fase 4")
    p.add_argument("--symbol", type=str, default="DIS", help="Ticker Yahoo Finance")
    p.add_argument("--start", type=str, default="2018-01-01")
    p.add_argument("--end", type=str, default="2024-07-20")
    p.add_argument("--lookback", type=int, default=60)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lstm-units", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.2)
    return p.parse_args()


# função main — fluxo completo: dados → treino → métricas → gravação em stock_lstm.paths.DATA_DIR.
def main() -> None:
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Baixando {args.symbol} ({args.start} → {args.end})...")
    # data_pipeline.download_prices / extract_close_series — coleta Yahoo Finance.
    df = download_prices(args.symbol, args.start, args.end)
    close = extract_close_series(df)

    # fit_scaler, build_sequences, train_val_test_split — pré-processamento e divisão temporal.
    scaler = fit_scaler(close)
    scaled = scaler.transform(close)
    x_all, y_all = build_sequences(scaled, args.lookback)
    x_train, y_train, x_val, y_val, x_test, y_test = train_val_test_split(x_all, y_all)

    print(
        f"Série: {len(close)} fechamentos → {len(x_all)} janelas "
        f"(treino {len(x_train)}, val {len(x_val)}, teste {len(x_test)})."
    )

    # model_builder.build_lstm_model — arquitetura Keras (duas LSTM + Dense).
    model = build_lstm_model(
        args.lookback, units_lstm=args.lstm_units, dropout=args.dropout
    )
    early_stop = EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
    )
    callbacks = [early_stop, reduce_lr]
    # keras.Model.fit — treino com validation_data e callbacks (EarlyStopping, ReduceLROnPlateau).
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    epochs_ran = len(history.history["loss"])
    if epochs_ran < args.epochs:
        print(
            f"EarlyStopping: treino parou em {epochs_ran}/{args.epochs} épocas "
            f"(patience={early_stop.patience} em val_loss)."
        )

    val_d = _metrics_on_split(model, x_val, y_val, scaler)
    v_mae, v_rmse, v_mape = val_d["mae"], val_d["rmse"], val_d["mape"]

    print("\n--- Validação ---")
    print(f"MAE:  {v_mae:.6f}")
    print(f"RMSE: {v_rmse:.6f}")
    print(f"MAPE: {v_mape:.4f}%")

    val_metrics_path = DATA_DIR / "val_metrics.json"
    with val_metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"mae": v_mae, "rmse": v_rmse, "mape": v_mape}, f, indent=2)

    test_d = _metrics_on_split(model, x_test, y_test, scaler)
    m_mae, m_rmse, m_mape = test_d["mae"], test_d["rmse"], test_d["mape"]

    print("\n--- Teste (hold-out) ---")
    print(f"MAE:  {m_mae:.6f}")
    print(f"RMSE: {m_rmse:.6f}")
    print(f"MAPE: {m_mape:.4f}%")

    metrics_path = DATA_DIR / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"mae": m_mae, "rmse": m_rmse, "mape": m_mape}, f, indent=2)

    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    cfg = {
        "symbol": args.symbol,
        "start_date": args.start,
        "end_date": args.end,
        "lookback": args.lookback,
        "lstm_units": args.lstm_units,
        "dropout": args.dropout,
        "epochs_max": args.epochs,
        "batch_size": args.batch_size,
        "epochs_ran": epochs_ran,
    }
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # experiment_history — load_experiment_history, find_baseline_for_comparison, upsert_completed_run, print_comparison_vs_previous.
    history_snapshot = load_experiment_history()
    baseline_run, comparison_mode = find_baseline_for_comparison(history_snapshot, cfg)
    upsert_completed_run(
        cfg,
        {"mae": v_mae, "rmse": v_rmse, "mape": v_mape},
        {"mae": m_mae, "rmse": m_rmse, "mape": m_mape},
    )
    print_comparison_vs_previous(
        val_metrics={"mae": v_mae, "rmse": v_rmse, "mape": v_mape},
        test_metrics={"mae": m_mae, "rmse": m_rmse, "mape": m_mape},
        current_parameters=cfg,
        baseline_run=baseline_run,
        comparison_mode=comparison_mode,
    )

    print(f"\nModelo salvo em {MODEL_PATH}")
    print(f"Scaler: {SCALER_PATH}")
    print(f"Config: {CONFIG_PATH}")
    print(f"Métricas (validação): {val_metrics_path}")
    print(f"Métricas (teste):     {metrics_path}")


if __name__ == "__main__":
    main()
