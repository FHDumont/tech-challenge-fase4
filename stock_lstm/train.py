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
from stock_lstm.paths import CONFIG_PATH, MODEL_DIR, MODEL_PATH, SCALER_PATH


def _print_test_metrics_readout(
    y_true_real: np.ndarray,
    m_mae: float,
    m_rmse: float,
    m_mape: float,
) -> None:
    # Isso não substitui um baseline formal nem o README — são regras práticas para ler o hold-out em voz alta no vídeo.
    mean_abs_price = float(np.mean(np.abs(y_true_real)))
    mae_como_pct_do_preco = (
        (m_mae / mean_abs_price * 100.0) if mean_abs_price > 1e-12 else float("nan")
    )

    print("\n--- Leitura das métricas de teste (bom / fraco — regras práticas) ---")

    # MAPE: erro médio em porcentagem do preço real; quanto menor, melhor a escala relativa.
    if m_mape < 5.0:
        print(
            "O MAPE no teste está abaixo de cerca de 5%, o que, na prática, costuma ser considerado "
            "um desempenho forte: em média o modelo erra pouco em relação ao valor real, em termos de porcentagem."
        )
    elif m_mape < 10.0:
        print(
            "O MAPE fica entre cerca de 5% e 10%: é um desempenho razoável para séries financeiras, "
            "principalmente se a ação for volátil — ainda assim dá margem para tentar mais épocas ou afinar hiperparâmetros."
        )
    elif m_mape < 20.0:
        print(
            "O MAPE passa dos 10% e fica abaixo de 20%: o resultado é mediano — o modelo captura parte da tendência, "
            "mas erra com frequência de forma relevante; vale comparar com a validação e com outras corridas."
        )
    else:
        print(
            "O MAPE está alto (da ordem de 20% ou mais): no teste, o modelo erra muito em termos relativos — "
            "é um sinal de que vale revisar arquitetura, janela lookback, regularização ou até o período de dados."
        )

    # MAE na unidade de preço, comparado à magnitude típica do ativo.
    if not np.isnan(mae_como_pct_do_preco):
        if mae_como_pct_do_preco < 3.0:
            print(
                f"O MAE representa cerca de {mae_como_pct_do_preco:.2f}% do preço médio absoluto no teste — "
                "ou seja, o erro médio é pequeno em relação ao tamanho típico do preço, o que reforça uma leitura positiva."
            )
        elif mae_como_pct_do_preco < 8.0:
            print(
                f"O MAE fica em torno de {mae_como_pct_do_preco:.2f}% do preço médio no teste: é aceitável, mas vale "
                "contextualizar com o que o investidor considera tolerável para aquele ativo."
            )
        else:
            print(
                f"O MAE equivale a cerca de {mae_como_pct_do_preco:.2f}% do preço médio no teste — "
                "erro médio grande em relação à escala do preço; isso alinha com uma leitura mais fraca das previsões."
            )

    # RMSE maior que MAE indica que alguns erros são bem maiores que a média (cauda pesada).
    if m_mae > 1e-12 and m_rmse > 1.35 * m_mae:
        print(
            "O RMSE está claramente acima do MAE: isso sugere que existem dias em que o modelo falha com erros "
            "bem maiores que a média — não basta olhar só para o erro médio, há picos para investigar."
        )
    elif m_mae > 1e-12 and m_rmse <= 1.15 * m_mae:
        print(
            "O RMSE está próximo do MAE: os erros são relativamente uniformes, sem muitos outliers enormes no teste."
        )

    print(
        "Observação: ‘bom’ ou ‘ruim’ depende sempre do objetivo, da volatilidade da ação e de um baseline simples "
        "(por exemplo, prever sempre o último fechamento); use esta leitura como guia de narração, não como verdade absoluta."
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treino LSTM — Tech Challenge Fase 4")
    # Tudo que vem da linha de comando são parâmetros que podemos mudar entre experimentos: ticker, datas, janela, épocas, tamanho do batch, tamanho da LSTM e dropout.
    p.add_argument("--symbol", type=str, default="DIS", help="Ticker Yahoo Finance")
    p.add_argument("--start", type=str, default="2018-01-01")
    p.add_argument("--end", type=str, default="2024-07-20")
    p.add_argument("--lookback", type=int, default=60)
    # Esse é o número MÁXIMO de épocas; o treino pode parar antes se o EarlyStopping decidir que já não vale a pena continuar.
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lstm-units", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Garantimos que a pasta model existe antes de salvar qualquer arquivo.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Primeiro passo: buscar os dados no mercado, para o símbolo e o período que escolhemos.
    print(f"Baixando {args.symbol} ({args.start} → {args.end})...")
    df = download_prices(args.symbol, args.start, args.end)
    close = extract_close_series(df)

    # Normalizamos os fechamentos e transformamos a série em pares (janela → próximo dia).
    scaler = fit_scaler(close)
    scaled = scaler.transform(close)
    x_all, y_all = build_sequences(scaled, args.lookback)
    # Separamos no tempo: treino para aprender, validação para guiar o treino, teste para uma última leitura sem termos “otimizado” em cima dele.
    x_train, y_train, x_val, y_val, x_test, y_test = train_val_test_split(x_all, y_all)

    # O EarlyStopping só mexe no número de ÉPOCAS (quantas voltas damos no conjunto de treino). Não apaga anos nem linhas do CSV:
    # todo o intervalo pedido já entrou no download, o scaler viu todos os fechamentos para definir min e max, e cada dia útil (exceto os primeiros “lookback” sem janela completa) aparece numa janela em treino, validação ou teste.
    print(
        "\n--- Cobertura dos dados do período (independente de parar na 18ª ou na 80ª época) ---"
    )
    print(
        f"Fechamentos carregados no intervalo pedido: {len(close)} linhas — é isso que o yfinance retornou entre {args.start} e {args.end}."
    )
    print(
        f"Janelas LSTM criadas a partir dessa série: {len(x_all)} (cada uma usa {args.lookback} dias consecutivos do passado). "
        f"Distribuição: treino {len(x_train)}, validação {len(x_val)}, teste {len(x_test)}."
    )
    print(
        "Parar o treino cedo não ignora o décimo ano nem um bull market no meio: só significa que o modelo parou de refazer voltas completas "
        "no bloco de treino porque a validação já não melhorava. Altas e quedas fortes do preço continuam refletidas nos dados e na normalização."
    )

    # Montamos a rede com os hiperparâmetros desta corrida e preparamos callbacks que olham para a validação, não só para o treino.
    model = build_lstm_model(
        args.lookback, units_lstm=args.lstm_units, dropout=args.dropout
    )
    # Guardamos o EarlyStopping numa variável para podermos ler patience e explicar no fim por que o treino parou antes das 80 épocas, se for o caso.
    early_stop = EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
    )
    callbacks = [early_stop, reduce_lr]
    # O primeiro número no log (ex.: “18/80”) mostra a época atual; o segundo é só o teto. O Keras pode interromper no meio graças ao EarlyStopping.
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
    print("\n--- Sobre o número de épocas (porque pode parar antes do “/80”) ---")
    if epochs_ran < args.epochs:
        print(
            f"O treino rodou {epochs_ran} época(s), embora o máximo pedido fosse {args.epochs}. "
            "Isso é esperado: o callback EarlyStopping monitora a val_loss na validação e, se ela não melhorar "
            f"durante {early_stop.patience} épocas seguidas, interrompe o treino para não gastar tempo piorando ou "
            "oscilando sem ganho. Os pesos em memória são os do melhor momento de validação (restore_best_weights=True)."
        )
    else:
        print(
            f"O treino completou as {args.epochs} épocas pedidas — a val_loss continuou dando sinais de melhoria "
            "até o fim, dentro da paciência do EarlyStopping, por isso não foi cortado no meio."
        )
    print(
        "Lembrete: épocas são ‘quantas vezes rever o treino’; o período de 10 anos (ou o que você pediu) já estava inteiro na pipeline acima."
    )

    # Passamos para a validação com calma: previmos todos os pontos do conjunto de validação e voltamos à escala de preços reais antes de medir MAE, RMSE e MAPE.
    y_val_pred_s = model.predict(x_val, verbose=0).flatten()
    y_val_inv = scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
    y_val_pred_inv = scaler.inverse_transform(y_val_pred_s.reshape(-1, 1)).flatten()
    v_mae = mae(y_val_inv, y_val_pred_inv)
    v_rmse = rmse(y_val_inv, y_val_pred_inv)
    v_mape = mape(y_val_inv, y_val_pred_inv)

    print("\n--- Métricas no conjunto de validação (ajuste de hiperparâmetros) ---")
    print(f"MAE:  {v_mae:.6f}")
    print(f"RMSE: {v_rmse:.6f}")
    print(f"MAPE: {v_mape:.4f}%")

    # Salvamos esses números em JSON para comparar corridas entre si sem depender só da memória.
    val_metrics_path = MODEL_DIR / "val_metrics.json"
    with val_metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"mae": v_mae, "rmse": v_rmse, "mape": v_mape}, f, indent=2)

    # Agora o conjunto de teste, que ficou esperando: mesma ideia, mas é o nosso hold-out final depois de escolhidos os hiperparâmetros.
    y_pred_s = model.predict(x_test, verbose=0).flatten()
    y_true = y_test
    y_pred = scaler.inverse_transform(y_pred_s.reshape(-1, 1)).flatten()
    y_true_inv = scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()

    m_mae = mae(y_true_inv, y_pred)
    m_rmse = rmse(y_true_inv, y_pred)
    m_mape = mape(y_true_inv, y_pred)

    print("\n--- Métricas no conjunto de teste ---")
    print(f"MAE:  {m_mae:.6f}")
    print(f"RMSE: {m_rmse:.6f}")
    print(f"MAPE: {m_mape:.4f}%")

    # Texto a seguir para ler em voz alta: interpreta se o hold-out parece forte ou fraco e explica o porquê em linguagem natural.
    _print_test_metrics_readout(y_true_inv, m_mae, m_rmse, m_mape)

    metrics_path = MODEL_DIR / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"mae": m_mae, "rmse": m_rmse, "mape": m_mape}, f, indent=2)

    # Por fim persistimos tudo que a API precisa: o modelo, o scaler e um JSON com lookback e demais opções desta corrida.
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
