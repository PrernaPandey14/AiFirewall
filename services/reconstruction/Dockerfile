FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app:/app/services

COPY services/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY services /app/services
COPY .env.example /app/.env

CMD ["uvicorn", "services.reconstruction.app.main:app", "--host", "0.0.0.0", "--port", "8400"]
