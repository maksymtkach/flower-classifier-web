FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /usr/local/app
COPY pyproject.toml .
COPY uv.lock .
RUN uv sync --frozen --no-dev
COPY ./src ./src
COPY ./config ./config
COPY ./models ./models
CMD uv run --no-sync uvicorn src.flower_web:app --host 0.0.0.0