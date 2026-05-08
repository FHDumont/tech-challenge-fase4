# Tech Challenge Fase 4 — LSTM para previsão de fechamento de ações

Projeto acadêmico (FIAP / Pós Machine Learning Engineering): pipeline completa de **coleta e pré-processamento**, **modelo LSTM** (TensorFlow/Keras), **treino com parte dos dados**, **avaliação na validação e no teste** (MAE, RMSE, MAPE), **persistência do modelo** e **API REST** (FastAPI) com **monitoramento** via métricas Prometheus (tempo de resposta e contadores HTTP).

> **Vídeo explicativo:** não incluído neste repositório (entrega opcional conforme enunciado).

## Requisitos atendidos (enunciado)

| Requisito | Implementação |
|-----------|----------------|
| Coleta de dados | `yfinance` — símbolo e período configuráveis no treino |
| Pré-processamento | Normalização MinMax, janelas deslizantes (`lookback`) |
| Modelo LSTM | Duas camadas LSTM + Dense, dropout, otimizador Adam |
| Treino / hiperparâmetros (item 2) | Parte dos dados para treino (~70%), validação (~15%) e teste (~15%); `model.fit` com `validation_data`; hiperparâmetros via CLI; EarlyStopping/ReduceLROnPlateau monitoram `val_loss`. Ver **seção 2.1** para baterias de testes e **histórico automático de corridas**. |
| Avaliação (item 2) | MAE, RMSE e **MAPE nos dados de validação** após o treino, impressos no terminal e em `data/val_metrics.json`. |
| Avaliação final (teste) | MAE, RMSE e MAPE no conjunto de **teste** (hold-out), em `data/test_metrics.json` — usar para relatório depois de escolher hiperparâmetros. |
| Salvar modelo (item 3) | `data/lstm_model.keras`, `data/close_scaler.pkl`, `data/training_config.json` — após desempenho satisfatório (ver **seção 2.1** abaixo) |
| API REST | FastAPI — `POST /predict` com histórico de fechamentos; `GET /predict/latest` (busca fechamentos no Yahoo pelo `symbol`/`lookback` de `training_config.json`); `GET /health` |
| Monitoramento | `GET /metrics` (Prometheus) + histograma customizado `stock_lstm_prediction_seconds`; stack opcional com Prometheus no `docker-compose.yml` |

## Estrutura do repositório

```
.
├── api/main.py              # FastAPI e métricas Prometheus
├── stock_lstm/
│   ├── train.py                  # Treino CLI
│   ├── compare_experiments.py    # Lista corridas salvas em experiments_history.json
│   ├── experiment_history.py     # Arquiva corrida anterior antes de sobrescrever métricas
│   ├── data_pipeline.py          # Dados (yfinance), sequências e divisão temporal
│   ├── model_builder.py          # Arquitetura LSTM
│   ├── inference.py              # Carrega artefatos e prevê
│   ├── metrics.py                # MAE, RMSE, MAPE
│   └── paths.py                  # Caminhos dos artefatos
├── data/                   # Gerado após o treino (volume Docker)
├── Instruction Video.md    # Roteiro do vídeo e mapa classe/função → demonstração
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

Exemplo alinhado ao enunciado (Cisco `CSCO`):

```bash
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-07
```

Parâmetros úteis: `--lookback 60`, `--epochs 80`, `--batch-size 32`, `--lstm-units 64`, `--dropout 0.2`.

Artefatos gerados em `data/`:

- `lstm_model.keras`
- `close_scaler.pkl`
- `training_config.json` — símbolo, datas, `lookback`, `lstm_units`, `dropout`, além de **`epochs_max`**, **`batch_size`** e **`epochs_ran`** (épocas efetivas após EarlyStopping)
- `val_metrics.json` (MAE, RMSE, MAPE na **validação** — item 2)
- `test_metrics.json` (MAE, RMSE, MAPE no **teste** — relatório final)
- `experiments_history.json` (opcional) — uma entrada por **conjunto distinto de parâmetros** de treino; ver **seção 2.1**

### 2.1 Itens 2 e 3 do enunciado: hiperparâmetros, validação e “desempenho satisfatório”

O **item 2** do PDF pede: treinar com **parte dos dados**, **ajustar hiperparâmetros** para melhorar o desempenho e **avaliar com dados de validação** usando métricas como MAE, RMSE e MAPE.

O **item 3** pede: **guardar o modelo** depois de um desempenho **satisfatório**.

Estes dois pontos encaixam assim no projeto:

| Fase | O que fazer |
|------|-------------|
| **Item 2 — durante as experiências** | Usar sempre o mesmo período/símbolo ao comparar hiperparâmetros. Decidir qual configuração é melhor olhando principalmente para **validação**: `val_loss` / `val_mae` no log do Keras, curvas de treino vs validação, e os valores em **`val_metrics.json`** (MAE, RMSE, MAPE em preço real na validação). |
| **Item 3 — quando já há um vencedor** | Só depois de escolhida a configuração, interpretar **`test_metrics.json`** como estimativa **final** em dados que o modelo não viu no ajuste. Se o resultado for aceitável para o grupo, **mantém-se** essa corrida como versão entregue (artefatos em `data/`) e faz-se o deploy da API. |

#### Papel de cada conjunto (parte dos dados)

- **Treino (~70%)** — o modelo aprende; é a “parte dos dados” principal do item 2.
- **Validação (~15%)** — usada em cada época (`validation_data=`) e para EarlyStopping; é aqui que se deve **comparar** corridas ao mudar `--lookback`, `--lstm-units`, `--dropout`, etc. Cumpre o pedido de **avaliar com dados de validação** e MAE/RMSE/MAPE (agora também gravados em `val_metrics.json`).
- **Teste (~15%)** — **não** deve ser usado para escolher hiperparâmetros (evita “vazar” o teste na decisão). Serve para **confirmar** a generalização depois da escolha — alinhado ao item 3 (só gravar/deploy quando estiver satisfeito com essa leitura).

#### O que comparar em cada teste (foco item 2)

Cada `python -m stock_lstm.train ...` **sobrescreve** `data/val_metrics.json` e `data/test_metrics.json`. Ao **final do treino**, o histórico em `data/experiments_history.json` é atualizado: **grava-se uma linha por combinação distinta** de parâmetros (`symbol`, datas, `lookback`, `lstm_units`, `dropout`, `epochs_max`, `batch_size`). Se você rodar de novo **com os mesmos parâmetros**, a entrada correspondente é **substituída** (não duplica).

O bloco de **comparação no terminal não usa todas as corridas de uma vez**: ele compara esta execução só com **uma** baseline — (1) se já existia uma entrada **com os mesmos parâmetros**, compara com essa (nova tentativa vs resultado anterior da mesma config); (2) senão, compara com a **última entrada do arquivo** (corrida anterior registrada, em geral com **parâmetros diferentes**). O vencedor local usa só métricas de **teste** (MAPE, MAE, RMSE — menor é melhor) e o comando `stock_lstm.train` para reproduzir.

Para listar o histórico salvo:

```bash
python -m stock_lstm.compare_experiments
python -m stock_lstm.compare_experiments --last 5
```

No fim da listagem, o melhor desempenho **no histórico inteiro** usa o mesmo critério (**teste**, depois validação só se faltar teste nas entradas). São exibidos JSON de parâmetros e comando CLI para reproduzir a melhor corrida.

Cada entrada no JSON inclui `recorded_at`, `parameters`, `val_metrics` e `test_metrics`, para comparar corridas com contexto reproduzível. Ainda é possível **copiar manualmente** os JSON entre experimentos, se quiser um arquivo por pasta (`experiments/run_a/`, etc.).

| Onde olhar | O que observar |
|------------|----------------|
| **Terminal — bloco “validação”** | MAE, RMSE, MAPE na validação (item 2 explícito). |
| **`val_metrics.json`** | Mesmos números para arquivo / tabela de hiperparâmetros. |
| **Curvas no treino** (`val_loss` vs `loss`) | Se `val_loss` sobe enquanto `loss` desce, há **overfitting** — tentar mais dropout, menos unidades LSTM ou outro `lookback`. |
| **`test_metrics.json`** | Usar **depois** de escolher a melhor config pela validação; confirma desempenho em hold-out. |

Significado das métricas (validação e teste, mesma interpretação):

| Métrica | O que observar |
|--------|----------------|
| **MAE** | Erro médio absoluto no preço (mesma unidade do ativo). Quanto menor, melhor. |
| **RMSE** | Penaliza erros grandes. Útil para detectar previsões “fora da curva”. |
| **MAPE** | Erro em porcentagem do valor real; pode distorcer se o preço for muito baixo. |

Critério de “adequado” **não é um número fixo**: depende do preço típico da ação. Exemplos de regras:

- **MAPE na validação** abaixo de um alvo que o grupo defina (ex. tentar **< 10%**, depois **< 7%**), **e** comportamento estável nas curvas.
- **MAE na validação** claramente melhor do que um **baseline simples** no mesmo conjunto (ex.: prever sempre o último fechamento), se calcularem esse baseline à parte.

Se o **teste** melhora mas a **validação** piora entre duas configs, prefira a que **valida melhor** (melhor equilíbrio, menos overfitting), não a que “sorteou” um teste baixo.

#### Exemplos de baterias de testes (comandos)

Use sempre o mesmo símbolo e intervalo de datas quando quiser **comparar só o efeito dos hiperparâmetros**. Exemplo base alinhado ao enunciado (`CSCO`, 2018–2024):

```bash
export PYTHONPATH="$(pwd)"

# Teste A — configuração padrão do projeto (referência)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-07 \
  --lookback 60 --epochs 80 --batch-size 32 --lstm-units 64 --dropout 0.2
# Anotar métricas de VALIDAÇÃO (item 2): terminal ou copiar data/val_metrics.json
# Opcionalmente também test_metrics.json para acompanhar o hold-out (não escolher hiperparâmetros só por ele)

# Teste B — janela mais curta (mais reativo a mudanças recentes; pode aumentar ruído)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-07 \
  --lookback 40 --epochs 80 --batch-size 32 --lstm-units 64 --dropout 0.2

# Teste C — mais regularização (combater overfitting se a curva de validação degradar)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-07 \
  --lookback 60 --epochs 80 --batch-size 32 --lstm-units 64 --dropout 0.35

# Teste D — mais capacidade (útil se underfitting: loss de treino e validação altas e próximas)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-07 \
  --lookback 60 --epochs 80 --batch-size 24 --lstm-units 96 --dropout 0.2

# Teste E — lotes maiores (gradientes mais estáveis; pode exigir mais épocas)
python -m stock_lstm.train --symbol CSCO --start 2018-01-01 --end 2026-05-07 \
  --lookback 60 --epochs 100 --batch-size 64 --lstm-units 64 --dropout 0.2
```

**Early stopping** já está ativo: nem sempre precisa ir até o fim das épocas; compare o que o Keras reporta em `val_loss` / `val_mae` ao longo das épocas (isso guia o **item 2**).

#### Como registrar resultados e não perder a melhor versão

Como `data/` é atualizado a cada treino:

1. O arquivo **`experiments_history.json`** guarda **uma linha por conjunto de parâmetros** (repetir os mesmos parâmetros **substitui** a linha). Use `python -m stock_lstm.compare_experiments` para revisar. Opcionalmente, copie também os JSON em `data/` para pastas por experimento, **ou** anote numa tabela.
2. **Escolha da melhor config:** com base na **validação** e nas curvas, não só num único número de teste.
3. Quando decidir a melhor corrida, treine de novo **uma vez** com essa configuração (ou restaure os arquivos salvos) e só então faça o **deploy da API** com esse `data/` (item 3).

#### Checklist rápido

**Item 2 (treino / hiperparâmetros / validação)**

- [ ] Várias corridas com hiperparâmetros diferentes; decisão guiada por **`val_metrics.json`** e `val_loss` / `val_mae`.
- [ ] MAE, RMSE e MAPE calculados **na validação** após o treino (terminal + arquivo).
- [ ] Sem overfitting extremo (validação não explode vs treino).

**Item 3 (desempenho satisfatório e salvamento)**

- [ ] **`test_metrics.json`** coerente com o que se espera depois da escolha (hold-out honesto).
- [ ] Resultado **reproduzível** com os mesmos `--symbol`, `--start`, `--end` e hiperparâmetros (pequenas variações CPU/GPU são normais).
- [ ] Artefatos finais presentes: `lstm_model.keras`, `close_scaler.pkl`, `training_config.json`, `val_metrics.json`, `test_metrics.json` (e, se houver várias corridas, `experiments_history.json` como registro opcional).

Quando estes pontos estiverem OK, os itens 2 e 3 estão alinhados ao PDF: **ajuste em validação → confirmação no teste → salvar e servir na API**.

### 3. Subir a API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- Documentação interativa: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Saúde: `GET /health`
- Métricas: `GET /metrics`

### 4. Como usar a API de previsão (`POST /predict`)

#### O que são esses números na prática?

Você envia uma lista `historical_closes` com **pelo menos** tantos valores quanto o `lookback` do modelo (veja `data/training_config.json` → campo `lookback`; o padrão do projeto é **60**).

Na prática, cada número é o **preço de fechamento de um dia de pregão** (idealmente o mesmo tipo de série do treino: fechamento **ajustado** por splits/dividendos, como o `yfinance` com `auto_adjust=True`). A ordem é **cronológica**: do **mais antigo** para o **mais recente**. Os últimos 60 itens são, literalmente, “os últimos 60 fechamentos que você teria visto no gráfico antes do dia que quer prever”.

- **Não** são 60 meses nem 60 anos: são **~60 dias úteis** (cerca de 3 meses de calendário, dependendo de feriados).
- Para a previsão fazer sentido, use **o mesmo ativo** (ou série muito parecida) com que o modelo foi treinado; o campo `symbol_trained` na resposta lembra qual ticker foi usado no treino.
- `steps: 1` → prevê **um** fechamento futuro (o próximo passo na lógica do modelo). `steps` maior → vários passos em modo autoregressivo.

#### Exemplo mínimo com `curl` (corpo genérico)

O valor exato de `lookback` precisa bater com o treino (ex.: 60):

```bash
curl -s -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"historical_closes": [/* lookback valores reais, mais antigo primeiro */], "steps": 1}'
```

#### Exemplo completo: buscar fechamentos no Yahoo e chamar a API

Na **raiz do repositório**, com venv ativo, `data/training_config.json` já gerado pelo treino e a API em `http://127.0.0.1:8000`. O script lê `symbol` e `lookback` desse JSON para não errar o tamanho da lista:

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
    raise SystemExit(
        f'Precisa de pelo menos {lookback} pregões; obtidos {len(closes)}. '
        'Aumente period no yfinance (por exemplo 2y ou max).'
    )

payload = {'historical_closes': closes, 'steps': 1}
print(json.dumps(payload))
" | curl -s -X POST "http://127.0.0.1:8000/predict" \
    -H "Content-Type: application/json" \
    -d @- | python -m json.tool
```

Saída típica (valores fictícios):

```json
{
  "predictions": [98.42],
  "lookback_required": 60,
  "symbol_trained": "CSCO"
}
```

**Dica:** no Swagger (`/docs`), você pode colar a lista `historical_closes` gerada pelo script acima (sem o `curl`) para testar no navegador.

`steps` > 1 usa predição **autoregressiva** (cada previsão entra na janela da seguinte).

### 5. Previsão sem enviar histórico (`GET /predict/latest`)

Se o servidor tiver **rede** até o Yahoo Finance, você pode omitir `historical_closes`: a API lê `symbol` e `lookback` de `data/training_config.json`, baixa os últimos `lookback` fechamentos ajustados (`yfinance`, `auto_adjust=True`) e aplica o mesmo fluxo do `POST /predict`.

```bash
curl -s "http://127.0.0.1:8000/predict/latest?steps=1" | python -m json.tool
```

Resposta típica inclui `data_source: "yfinance"`. Se o Yahoo não devolver pregões suficientes ou o ticker falhar, a API pode responder **502** com detalhe no corpo. **503** indica artefatos do modelo ausentes (igual ao `/predict`).

## Docker

### Build e execução da API

O diretório `data/` no host é montado em `/app/data`. **Treine antes** (localmente ou copiando artefatos) para que a API encontre o modelo.

```bash
python -m stock_lstm.train   # gera ./data/*
docker compose build api
docker compose up api
```

API em [http://localhost:8000](http://localhost:8000).

### Prometheus (monitoramento em produção)

```bash
docker compose up
```

- Prometheus UI: [http://localhost:9090](http://localhost:9090)
- Alvo configurado para coletar (scrape) `api:8000/metrics` na rede do Compose (`scrape_interval: 15s` em `prometheus.yml`).

#### Verificar se está funcionando

1. Com a API e o Prometheus no ar, chame alguns endpoints (`GET /health`, `POST /predict`, `GET /predict/latest`) para gerar tráfego.
2. No Prometheus: **Status → Targets** — o job `stock-lstm-api` deve aparecer como **UP**.
3. Aguarde pelo menos um intervalo de scrape (~15 s) após as requisições; métricas cumulativas (contadores e histogramas) ficam mais legíveis com `rate()` ou `increase()` em uma janela (ex.: `[5m]`).
4. Opcional: inspecione o texto bruto em `http://localhost:8000/metrics` (API exposta no host) para ver nomes e labels exatos.

#### Métricas expostas pela API

| Origem | O que mede |
|--------|------------|
| `prometheus-fastapi-instrumentator` | Contadores e histogramas HTTP — em geral nomes como `http_requests_total`, `http_request_duration_seconds_*` (latência por rota/método conforme labels). |
| Histograma customizado | `stock_lstm_prediction_seconds` — tempo gasto **só na inferência LSTM** (não inclui serialização HTTP); buckets definidos em `api/main.py`. |

Para **CPU/memória do contêiner**, o Prometheus deste `docker-compose` não coleta process stats por padrão; use `docker stats` ou o monitoramento do provedor em deploy.

#### Expressões no Prometheus (aba Graph)

Digite na caixa de consulta; use o autocomplete ou o **metrics explorer** para confirmar nomes se o Instrumentator usar um prefixo ligeiramente diferente.

**Requisições por segundo (taxa média nos últimos 5 minutos):**

```promql
rate(http_requests_total[5m])
```

**Filtrar por rota** (ajuste `handler` ao que aparecer nos seus labels, ex.: `/predict`):

```promql
rate(http_requests_total{handler="/predict"}[5m])
```

**Latência HTTP aproximada (percentil 95), se existir histograma `http_request_duration_seconds`:**

```promql
histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket[5m])) by (le, handler))
```

**Tempo médio de inferência LSTM** (razão `_sum` / `_count` do histograma):

```promql
rate(stock_lstm_prediction_seconds_sum[5m]) / rate(stock_lstm_prediction_seconds_count[5m])
```

**Percentil 95 da inferência:**

```promql
histogram_quantile(0.95, sum(rate(stock_lstm_prediction_seconds_bucket[5m])) by (le))
```

**Ver se já houve predições registradas** (contador de observações no histograma):

```promql
stock_lstm_prediction_seconds_count
```

Se alguma query não retornar série, confira em `/metrics` os nomes reais (`http_*` vs prefixos do Instrumentator) e repita com os labels corretos.

## Link da API em produção

Após publicar (Render, Fly.io, AWS ECS, GCP Cloud Run, Azure Container Apps, etc.), **atualize esta seção** com a URL pública, por exemplo:

- **Produção:** `https://SEU-SERVICO.example.com`

(Inclua também variáveis de ambiente e política de volume/armazenamento do modelo, se aplicável.)

## Observações

- O desempenho preditivo **não** é garantia de retorno financeiro; o foco é didático (séries temporais + deploy).
- Dados vêm do Yahoo Finance via `yfinance`; indisponibilidade temporária da API pode afetar o treino.
- Pelo `.gitignore`, os JSON em `data/` (incluindo `experiments_history.json`) não entram no Git por padrão — copie ou exporte o histórico se precisar versioná-lo na entrega.

## Licença

Uso educacional — Tech Challenge Fase 4.
