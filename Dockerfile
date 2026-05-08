# Imagem da API — multistage: imagem final menor (sem toolchain) e build com cache de pip (BuildKit).
# Build: DOCKER_BUILDKIT=1 docker compose build
# Fluxo típico: treinar localmente → pasta model/ com .keras e .pkl → docker compose up.

# -----------------------------------------------------------------------------
# Stage 1: dependências Python (compila wheels nativos se necessário)
# -----------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=100

WORKDIR /build

# Apenas aqui: compiladores para pacotes que não têm wheel p/ a plataforma alvo
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .

# Cache de pip fica fora das layers — rebuilds após mudanças só no código são bem mais rápidos
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt

# -----------------------------------------------------------------------------
# Stage 2: runtime mínimo — só interpretador + venv + app
# -----------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# libgomp1: OpenMP usado por TensorFlow/NumPy em muitas builds Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

COPY stock_lstm ./stock_lstm
COPY api ./api

RUN mkdir -p /app/model

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
