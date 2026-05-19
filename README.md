# Tech Challenge Fase 4 — LSTM para previsão de fechamento de ações

Pipeline de **coleta e pré-processamento** de preços (Yahoo Finance), **modelo LSTM** (TensorFlow/Keras), **treino** com divisão temporal treino/validação/teste, **métricas** (MAE, RMSE, MAPE), **persistência de artefatos** e **API REST** (FastAPI) com **métricas Prometheus**.

## O que o projeto faz

| Componente | Descrição |
|------------|-----------|
| Dados | `yfinance` — símbolo e período configuráveis no treino |
| Pré-processamento | MinMaxScaler, janelas deslizantes (`lookback`) |
| Modelo | Duas camadas LSTM + Dense, dropout, Adam |
| Treino | ~70% treino, ~15% validação, ~15% teste; EarlyStopping e ReduceLROnPlateau em `val_loss` |
| Métricas | MAE, RMSE e MAPE em validação e teste |
| Artefatos | `data/lstm_model.keras`, `data/close_scaler.pkl`, `data/training_config.json`, JSONs de métricas |
| API | `POST /predict`, `GET /predict/latest`, `GET /health`, `GET /metrics` |
| Monitoramento | Prometheus (histograma `stock_lstm_prediction_seconds` + instrumentação HTTP) |

## Estrutura do repositório

```
.
├── api/main.py              # FastAPI e métricas Prometheus
├── stock_lstm/
│   ├── train.py                  # Treino CLI
│   ├── compare_experiments.py    # Lista corridas em experiments_history.json
│   ├── experiment_history.py     # Histórico por conjunto de parâmetros
│   ├── data_pipeline.py          # yfinance, sequências, divisão temporal
│   ├── model_builder.py          # Arquitetura LSTM
│   ├── inference.py              # Carrega artefatos e prevê
│   ├── metrics.py                # MAE, RMSE, MAPE
│   └── paths.py                  # Caminhos dos artefatos
├── data/                   # Gerado após o treino (volume Docker)
├── Dockerfile
├── docker-compose.yml       # API e Prometheus
├── prometheus.yml
├── requirements.txt
└── README.md
```

## Pré-requisitos

- Python 3.11+
- (Opcional) Docker e Docker Compose

## Uso local

### 1. Ambiente virtual e dependências

```bash
cd tech-challenge-fase4
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH="$(pwd)"  # Windows: set PYTHONPATH=%CD%
```

### 2. Treinar o modelo

```bash
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-18
```

Parâmetros úteis: `--lookback 60`, `--epochs 80`, `--batch-size 32`, `--lstm-units 64`, `--dropout 0.2`.

Artefatos em `data/`:

- `lstm_model.keras`, `close_scaler.pkl`, `training_config.json`
- `val_metrics.json` — MAE, RMSE, MAPE na validação
- `test_metrics.json` — MAE, RMSE, MAPE no teste (hold-out)
- `experiments_history.json` (opcional) — uma entrada por conjunto distinto de parâmetros

### 3. Hiperparâmetros e histórico de corridas

A série é dividida no tempo (sem embaralhar): treino para aprender, validação para comparar configurações durante o ajuste, teste para confirmar generalização depois da escolha.

Cada `python -m stock_lstm.train ...` atualiza `val_metrics.json` e `test_metrics.json`. O histórico em `experiments_history.json` guarda **uma linha por combinação de parâmetros**; repetir os mesmos parâmetros **substitui** a entrada.

```bash
python -m stock_lstm.compare_experiments
python -m stock_lstm.compare_experiments --last 5
```

Use principalmente **validação** (`val_metrics.json`, `val_loss` no log) para escolher hiperparâmetros. Consulte `test_metrics.json` depois de definir a configuração final.

| Métrica | Interpretação |
|--------|----------------|
| **MAE** | Erro médio absoluto no preço (mesma unidade do ativo) |
| **RMSE** | Penaliza erros grandes |
| **MAPE** | Erro percentual; pode distorcer com preços muito baixos |

Exemplos de variações (mesmo símbolo e datas para comparar só hiperparâmetros):

```bash
export PYTHONPATH="$(pwd)"

# Teste A — configuração padrão do projeto (referência)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-18 \
  --lookback 60 --epochs 80 --batch-size 32 --lstm-units 64 --dropout 0.2

# Teste B — janela mais curta (mais reativo a mudanças recentes; pode aumentar ruído)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-18 \
  --lookback 40 --epochs 80 --batch-size 32 --lstm-units 64 --dropout 0.2

# Teste C — mais regularização (combater overfitting se a curva de validação degradar)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-18 \
  --lookback 60 --epochs 80 --batch-size 32 --lstm-units 64 --dropout 0.35

# Teste D — mais capacidade (útil se underfitting: loss de treino e validação altas e próximas)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-18 \
  --lookback 60 --epochs 80 --batch-size 24 --lstm-units 96 --dropout 0.2

# Teste E — lotes maiores (gradientes mais estáveis; pode exigir mais épocas)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-18 \
  --lookback 60 --epochs 100 --batch-size 64 --lstm-units 64 --dropout 0.2
```

### 4. Subir a API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- Documentação: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Saúde: `GET /health`
- Métricas: `GET /metrics`

### 5. `POST /predict`

Envie `historical_closes` com **pelo menos** `lookback` valores (ver `data/training_config.json`; padrão **60**). Ordem **cronológica**, do mais antigo ao mais recente. Cada valor é fechamento diário (ajustado, como no treino com `auto_adjust=True`).

```bash
curl -s -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"historical_closes": [/* lookback valores, mais antigo primeiro */], "steps": 1}'
```

Exemplo buscando fechamentos no Yahoo (raiz do repo, venv ativo, API rodando):

```bash
export PYTHONPATH="$(pwd)"
python -c "
import json
from pathlib import Path
import pandas as pd
import yfinance as yf

cfg = json.loads(Path('data/training_config.json').read_text(encoding='utf-8'))
ticker = cfg['symbol']
lookback = int(cfg['lookback'])

df = yf.download(ticker, period='12mo', progress=False, auto_adjust=True)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)
closes = df['Close'].astype(float).tail(lookback).tolist()
if len(closes) < lookback:
    raise SystemExit(f'Precisa de {lookback} pregões; obtidos {len(closes)}.')

payload = {'historical_closes': closes, 'steps': 1}
print(json.dumps(payload))
" | curl -s -X POST "http://127.0.0.1:8000/predict" \
    -H "Content-Type: application/json" \
    -d @- | python -m json.tool
```

`steps` > 1 usa predição autoregressiva (cada saída entra na janela da seguinte).

### 6. `GET /predict/latest`

A API lê `symbol` e `lookback` de `training_config.json`, baixa os últimos fechamentos via `yfinance` e prevê.

```bash
curl -s "http://127.0.0.1:8000/predict/latest?steps=1" | python -m json.tool
```

**502** se o Yahoo não retornar dados suficientes; **503** se faltarem artefatos do modelo.

## Docker

Treine antes (ou monte `data/` com artefatos existentes):

```bash
python -m stock_lstm.train
docker compose build api
docker compose up api
```

API em [http://localhost:8000](http://localhost:8000).

Prometheus (API + scrape):

```bash
docker compose up
```

- UI: [http://localhost:9090](http://localhost:9090)
- Alvo: `api:8000/metrics` (`scrape_interval: 15s` em `prometheus.yml`)

Verificação rápida: **Status → Targets** com job `stock-lstm-api` **UP**; gere tráfego em `/health`, `/predict` e `/predict/latest`.

| Métrica | Origem |
|--------|--------|
| `http_requests_total`, `http_request_duration_seconds_*` | prometheus-fastapi-instrumentator |
| `stock_lstm_prediction_seconds` | Tempo só da inferência LSTM (`api/main.py`) |

Exemplos PromQL:

```promql
rate(http_requests_total[5m])
rate(stock_lstm_prediction_seconds_sum[5m]) / rate(stock_lstm_prediction_seconds_count[5m])
histogram_quantile(0.95, sum(rate(stock_lstm_prediction_seconds_bucket[5m])) by (le))
```

## Deploy em produção

Após publicar (Render, Fly.io, AWS, GCP, Azure, etc.), documente aqui a URL pública, por exemplo:

- **Produção:** `https://SEU-SERVICO.example.com`

## Observações

- Previsões **não** são recomendação financeira; o foco é série temporal e deploy.
- Dados via Yahoo Finance (`yfinance`); indisponibilidade temporária afeta treino e `/predict/latest`.
- Arquivos em `data/` estão no `.gitignore` por padrão — copie ou exporte se precisar versionar artefatos.

## Licença

Uso educacional — Tech Challenge Fase 4.
