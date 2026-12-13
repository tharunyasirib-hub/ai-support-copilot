FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs
RUN pip install --no-cache-dir ".[kafka]"
USER app
ENV COPILOT_DOCS_PATH=/app/docs
EXPOSE 8000
CMD ["uvicorn", "copilot.app:app", "--host", "0.0.0.0", "--port", "8000"]
