"""CLI para listar corridas arquivadas em data/experiments_history.json."""

from __future__ import annotations

import argparse
from pathlib import Path

from stock_lstm.experiment_history import HISTORY_PATH, dump_history_summary


# função main — execute `python -m stock_lstm.compare_experiments` para listar o histórico.
def main() -> None:
    p = argparse.ArgumentParser(
        description="Lista corridas de treino salvas para comparação"
    )
    p.add_argument(
        "--history-file",
        type=Path,
        default=HISTORY_PATH,
        help=f"Caminho do JSON de histórico (padrão: {HISTORY_PATH})",
    )
    p.add_argument(
        "--last",
        type=int,
        default=None,
        metavar="N",
        help="Mostrar apenas as últimas N corridas",
    )
    args = p.parse_args()
    dump_history_summary(path=args.history_file, max_runs=args.last)


if __name__ == "__main__":
    main()
