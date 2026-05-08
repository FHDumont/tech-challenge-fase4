"""Define onde ficam salvos o modelo, o normalizador e a configuração — treino e API usam os mesmos caminhos."""

from pathlib import Path

# A raiz do projeto é a pasta que contém stock_lstm e api — assim os caminhos funcionam tanto se rodarmos da raiz quanto se importarmos o pacote.
ROOT = Path(__file__).resolve().parents[1]
# Tudo que o treino gera e a API consome fica concentrado em model/, o que simplifica Docker e cópias de artefatos.
MODEL_DIR = ROOT / "model"

# O arquivo .keras é o modelo que a API vai carregar depois do treino.
MODEL_PATH = MODEL_DIR / "lstm_model.keras"

# O scaler guarda a escala dos preços; sem ele, a API não normalizaria como no treino.
SCALER_PATH = MODEL_DIR / "close_scaler.pkl"

# Aqui ficam lookback, ticker e hiperparâmetros — a API precisa do lookback para validar o pedido.
CONFIG_PATH = MODEL_DIR / "training_config.json"
