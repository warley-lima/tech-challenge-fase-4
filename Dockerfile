FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VERSION=1.7.1 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_CREATE=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sSL https://install.python-poetry.org | python3 -
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

# --- AJUSTE AQUI: Busca os arquivos de dependência dentro de /src ---
COPY src/pyproject.toml src/poetry.lock* ./

RUN poetry install --only main --no-root

# --- AJUSTE AQUI: Copia tudo de /src para a raiz do container (/app) ---
# Como o best_config.json está em /src, ele será copiado aqui automaticamente
COPY src/ . 

# Define o PYTHONPATH para que o container enxergue a pasta 'app' como módulo
ENV PYTHONPATH=/app

EXPOSE 8000

# Comando de inicialização atualizado
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]