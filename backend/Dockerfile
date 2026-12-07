FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.11.20
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml uv.lock ./
# CatBoost (группа ml) нужен только экспериментам и в образ демо не входит.
RUN uv sync --frozen --no-default-groups
COPY alembic.ini ./
COPY app ./app
COPY migrations ./migrations
# Только сохранённая сводка для экрана сравнения; код экспериментов в образ не входит.
COPY experiments/results/block2-pass1/summary.json experiments/results/block2-pass1/config.json ./experiments/results/block2-pass1/
ENV PATH=/opt/venv/bin:$PATH
RUN useradd --system app
USER app
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && python -m app.seed && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
