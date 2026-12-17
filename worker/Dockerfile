FROM python:3.12-slim

WORKDIR /app

COPY worker/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY worker/ ./worker/

ENV MODEL_DIR=/models/distilbert-sst2

EXPOSE 8001

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

CMD ["uvicorn", "worker.server:app", "--host", "0.0.0.0", "--port", "8001"]
