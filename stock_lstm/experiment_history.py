"""Histórico de corridas de treino: arquiva métricas e parâmetros antes de sobrescrever artefatos.

Funções principais — upsert_completed_run, find_baseline_for_comparison,
print_comparison_vs_previous, dump_history_summary (usada por compare_experiments).
"""

from __future__ import annotations

import json
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from stock_lstm.paths import CONFIG_PATH, DATA_DIR

# Chaves que definem “mesma corrida” para deduplicar o histórico (epochs_ran não entra — só CLI/config).
_DEDUP_KEYS: tuple[str, ...] = (
    "symbol",
    "start_date",
    "end_date",
    "lookback",
    "lstm_units",
    "dropout",
    "epochs_max",
    "batch_size",
)

HISTORY_FILENAME = "experiments_history.json"
HISTORY_PATH = DATA_DIR / HISTORY_FILENAME

# Ordem de desempate: todas quanto menor melhor; MAPE primeiro (foco item 2 / escala relativa).
_METRIC_KEYS_LEX: tuple[str, ...] = ("mape", "mae", "rmse")


def _lex_compare_lower_is_better(a: dict[str, Any], b: dict[str, Any]) -> int:
    """Retorna <0 se a é melhor que b, >0 se b é melhor que a, 0 se empate."""
    for k in _METRIC_KEYS_LEX:
        try:
            va = float(a[k])
            vb = float(b[k])
        except (KeyError, TypeError, ValueError):
            continue
        if va < vb - 1e-12:
            return -1
        if va > vb + 1e-12:
            return 1
    return 0


def _canonical_training_params(d: Any) -> dict[str, Any]:
    """Normaliza parâmetros para igualdade (treino reproduzível com mesma CLI)."""
    defaults: dict[str, Any] = {
        "symbol": "DIS",
        "start_date": "2018-01-01",
        "end_date": "2024-07-20",
        "lookback": 60,
        "lstm_units": 64,
        "dropout": 0.2,
        "epochs_max": 80,
        "batch_size": 32,
    }
    if not isinstance(d, dict):
        d = {}
    out: dict[str, Any] = {}
    for k in _DEDUP_KEYS:
        raw = d.get(k, defaults[k])
        if k in ("lookback", "lstm_units", "epochs_max", "batch_size"):
            out[k] = int(raw)
        elif k == "dropout":
            out[k] = round(float(raw), 9)
        else:
            out[k] = str(raw)
    return out


def params_match_for_history(a: Any, b: Any) -> bool:
    """True se as duas configs de treino são consideradas a mesma execução (substitui entrada no histórico)."""
    return _canonical_training_params(a) == _canonical_training_params(b)


def format_train_command(params: dict[str, Any]) -> str:
    """Linha de comando equivalente ao `stock_lstm.train` para repetir a corrida com os mesmos parâmetros."""
    parts = [
        "python",
        "-m",
        "stock_lstm.train",
        "--symbol",
        str(params.get("symbol", "DIS")),
        "--start",
        str(params.get("start_date", "2018-01-01")),
        "--end",
        str(params.get("end_date", "2024-07-20")),
        "--lookback",
        str(int(params.get("lookback", 60))),
        "--epochs",
        str(int(params.get("epochs_max", 80))),
        "--batch-size",
        str(int(params.get("batch_size", 32))),
        "--lstm-units",
        str(int(params.get("lstm_units", 64))),
        "--dropout",
        str(float(params.get("dropout", 0.2))),
    ]
    return " ".join(shlex.quote(p) for p in parts)


def _best_run_index_for_field(runs: list[dict[str, Any]], field: str) -> int | None:
    """Índice da corrida com melhor métricas no campo indicado (ex.: test_metrics, val_metrics)."""
    best_i: int | None = None
    best_m: dict[str, Any] | None = None
    for i, run in enumerate(runs):
        m = run.get(field)
        if not isinstance(m, dict) or not m:
            continue
        if best_m is None:
            best_i = i
            best_m = m
            continue
        if _lex_compare_lower_is_better(m, best_m) < 0:
            best_i = i
            best_m = m
    return best_i


def _index_best_run_prefer_test(
    runs: list[dict[str, Any]],
) -> tuple[int | None, str]:
    """Melhor corrida no histórico: prioriza métricas de teste (hold-out); senão validação."""
    i_test = _best_run_index_for_field(runs, "test_metrics")
    if i_test is not None:
        return i_test, "teste (hold-out)"
    i_val = _best_run_index_for_field(runs, "val_metrics")
    if i_val is not None:
        return (
            i_val,
            "validação (registros sem métricas de teste completas no histórico)",
        )
    return None, ""


def _parse_history_payload(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict) and isinstance(data.get("runs"), list):
        return [x for x in data["runs"] if isinstance(x, dict)]
    return []


def _load_history_from_file(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        return _parse_history_payload(data)
    except (json.JSONDecodeError, OSError):
        return []


def _load_history_list() -> list[dict[str, Any]]:
    return _load_history_from_file(HISTORY_PATH)


def load_experiment_history() -> list[dict[str, Any]]:
    """Conteúdo atual de ``experiments_history.json``."""
    return _load_history_list()


def _save_history_list(runs: list[dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2, ensure_ascii=False)


def find_baseline_for_comparison(
    history: list[dict[str, Any]],
    current_cfg: dict[str, Any],
) -> tuple[
    dict[str, Any] | None, Literal["same_params", "previous_chronological", "none"]
]:
    """Define com qual entrada anterior comparar esta execução (antes do upsert).

    - ``same_params``: já existia uma entrada com os mesmos parâmetros de treino — compara com ela.
    - ``previous_chronological``: parâmetros novos — compara com a última entrada do histórico (corrida imediatamente anterior no arquivo).
    - ``none``: histórico vazio — primeira execução registrada.
    """
    for e in history:
        if params_match_for_history(e.get("parameters"), current_cfg):
            return e, "same_params"
    if history:
        return history[-1], "previous_chronological"
    return None, "none"


def upsert_completed_run(
    parameters: dict[str, Any],
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
) -> None:
    """Grava a corrida no histórico: se já existir entrada com os mesmos parâmetros, remove-a e grava uma nova (substitui)."""
    runs = _load_history_list()
    runs = [
        r for r in runs if not params_match_for_history(r.get("parameters"), parameters)
    ]
    record: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "parameters": dict(parameters),
        "val_metrics": dict(val_metrics),
        "test_metrics": dict(test_metrics),
    }
    runs.append(record)
    _save_history_list(runs)


def print_comparison_vs_previous(
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    current_parameters: dict[str, Any] | None = None,
    baseline_run: dict[str, Any] | None = None,
    comparison_mode: Literal["same_params", "previous_chronological", "none"] = "none",
) -> None:
    """Compara esta corrida com uma baseline escolhida em ``find_baseline_for_comparison`` (não com todo o histórico)."""
    runs = _load_history_list()

    if comparison_mode == "none" or baseline_run is None:
        print("\n--- Comparação com execução anterior ---")
        print(
            "Primeira corrida registrada neste histórico — não há execução anterior para comparar."
        )
        print(
            f"\n  Entradas distintas no histórico após este treino: {len(runs)} — {HISTORY_PATH}"
        )
        return

    prev = baseline_run
    pv = prev.get("val_metrics") or {}
    pt = prev.get("test_metrics") or {}
    prev_params = prev.get("parameters")
    if not isinstance(prev_params, dict):
        prev_params = {}

    def _line(
        label: str, old: dict[str, Any], new: dict[str, float], keys: tuple[str, ...]
    ) -> None:
        print(f"\n  {label}")
        for k in keys:
            o = old.get(k)
            n = new.get(k)
            if o is None or n is None:
                continue
            try:
                delta = float(n) - float(o)
                sign = "+" if delta >= 0 else ""
                print(
                    f"    {k}: baseline={float(o):.6f}  atual={float(n):.6f}  Δ={sign}{delta:.6f}"
                )
            except (TypeError, ValueError):
                print(f"    {k}: baseline={o!r}  atual={n!r}")

    if comparison_mode == "same_params":
        print("\n--- Comparação com a última execução destes mesmos parâmetros ---")
        print(
            "  (O histórico não duplica o mesmo conjunto de hiperparâmetros — a entrada anterior foi substituída.)"
        )
    else:
        print(
            "\n--- Comparação com a corrida anterior no histórico (parâmetros diferentes desta execução) ---"
        )
        print(
            "  Não é comparação com todas as corridas — só com a última entrada antes desta."
        )

    print("  (Métricas menores costumam ser melhores.)")
    _line("Validação", pv, val_metrics, ("mae", "rmse", "mape"))
    _line("Teste", pt, test_metrics, ("mae", "rmse", "mape"))

    print(
        "\n  --- Melhor resultado nesta comparação (critério: TESTE — MAPE, MAE, RMSE) ---"
    )
    if not pt or not test_metrics:
        print(
            "  Não há métricas de teste suficientes para comparar (baseline ou atual)."
        )
    else:
        r_test = _lex_compare_lower_is_better(test_metrics, pt)
        if r_test < 0:
            print("  Melhor no teste: execução atual.")
            print(f"  Parâmetros salvos em {CONFIG_PATH}.")
            if current_parameters:
                print("  Para repetir:")
                print(f"    {format_train_command(current_parameters)}")
        elif r_test > 0:
            print(
                "  Melhor no teste: baseline (execução anterior à atual neste quadro). "
                "Para reproduzir a baseline:"
            )
            if prev_params:
                print(f"    {format_train_command(prev_params)}")
                print(
                    "  JSON dos parâmetros:\n  "
                    + json.dumps(prev_params, indent=2, ensure_ascii=False).replace(
                        "\n", "\n  "
                    )
                )
            else:
                print("  (Parâmetros da baseline não estavam no histórico.)")
        else:
            print(
                "  Empate no teste entre baseline e execução atual (mesmo critério lexicográfico)."
            )
            if current_parameters:
                print(f"  Parâmetros atuais em {CONFIG_PATH}:")
                print(f"    {format_train_command(current_parameters)}")

    print(
        f"\n  Distintos no histórico após este treino: {len(runs)} entrada(s) — {HISTORY_PATH}"
    )


def dump_history_summary(path: Path | None = None, max_runs: int | None = None) -> None:
    """Imprime um resumo das corridas salvas (uso pelo módulo compare_experiments)."""
    out = path or HISTORY_PATH
    total_runs = _load_history_from_file(out)
    if not total_runs:
        print(
            f"Nenhuma corrida em {out}. Rode o treino pelo menos uma vez para gerar o histórico."
        )
        return

    runs = total_runs[-max_runs:] if max_runs is not None else total_runs

    print(f"Histórico: {len(total_runs)} corrida(s) total — exibindo {len(runs)}.\n")
    for i, run in enumerate(runs, start=1):
        when = run.get("recorded_at", "?")
        p = run.get("parameters") or {}
        sym = p.get("symbol", "?")
        vm = run.get("val_metrics") or {}
        tm = run.get("test_metrics") or {}
        print(f"[{i}] {when}  symbol={sym}")
        print(
            f"    val  MAE={vm.get('mae')} RMSE={vm.get('rmse')} MAPE={vm.get('mape')}"
        )
        print(
            f"    test MAE={tm.get('mae')} RMSE={tm.get('rmse')} MAPE={tm.get('mape')}"
        )
        print(f"    params: {json.dumps(p, ensure_ascii=False)}")
        print()

    best_i, best_reason = _index_best_run_prefer_test(total_runs)
    if best_i is not None:
        br = total_runs[best_i]
        when_b = br.get("recorded_at", "?")
        bp = br.get("parameters") if isinstance(br.get("parameters"), dict) else {}
        print(
            "--- Melhor corrida no histórico (critério: TESTE — MAPE, MAE, RMSE; menor é melhor) ---"
        )
        print(f"Critério aplicado: {best_reason}.")
        print(
            f"Entrada global #{best_i + 1}/{len(total_runs)} — {when_b} — "
            f"symbol={bp.get('symbol', '?')}"
        )
        tm_b = br.get("test_metrics") or {}
        vm_b = br.get("val_metrics") or {}
        print(
            f"    test MAE={tm_b.get('mae')} RMSE={tm_b.get('rmse')} MAPE={tm_b.get('mape')}"
        )
        if vm_b:
            print(
                f"    val  MAE={vm_b.get('mae')} RMSE={vm_b.get('rmse')} MAPE={vm_b.get('mape')}"
            )
        print("  Para executar de novo com os mesmos parâmetros:")
        if bp:
            print(f"    {format_train_command(bp)}")
            print(
                "  Parâmetros (JSON):\n  "
                + json.dumps(bp, indent=2, ensure_ascii=False).replace("\n", "\n  ")
            )
        if max_runs is not None and runs:
            start_visible = len(total_runs) - len(runs)
            if best_i < start_visible:
                print(
                    "(Esta entrada não aparece na janela --last exibida acima; "
                    "rode sem --last para ver todas.)"
                )
