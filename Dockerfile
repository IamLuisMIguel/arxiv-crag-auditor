FROM python:3.12-slim

# Copia el binario oficial de uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Optimiza uv para contenedores (compila bytecode y copia paquetes en vez de symlinks)
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Instala primero solo las dependencias para aprovechar la caché de capas de Docker
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Copia el código fuente
COPY src/ ./src/

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]