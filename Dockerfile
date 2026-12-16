
FROM python:3.13.16-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434/v1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run the final Qwen3 4B benchmark.
# Ollama must be running on the host machine.
CMD ["python", "-m", "src.main", "--config", "configs/config.yaml"]
