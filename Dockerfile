# messy-erp API: benchmark runs, leaderboard, read-only tools over HTTP, Prometheus metrics
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[all]"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
USER app
WORKDIR /home/app
ENV MESSYERP_DB=/home/app/data/erp.db \
    MESSYERP_STORE=sqlite:////home/app/data/runs.db \
    MESSYERP_BASE_URL=http://ollama:11434/v1
RUN mkdir -p data && messyerp generate --out data/erp.db --seed 7
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "messyerp.api:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
