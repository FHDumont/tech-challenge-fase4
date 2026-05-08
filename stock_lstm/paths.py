"""Caminhos dos artefatos de treino (pasta `data/` na raiz do projeto)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Constante DATA_DIR — pasta onde train.py grava modelo, scaler, JSONs e histórico.
DATA_DIR = ROOT / "data"
MODEL_PATH = DATA_DIR / "lstm_model.keras"
SCALER_PATH = DATA_DIR / "close_scaler.pkl"
CONFIG_PATH = DATA_DIR / "training_config.json"
