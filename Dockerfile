FROM python:3.11-slim

WORKDIR /app

# System deps for lxml and building wheels
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libxml2-dev libxslt-dev && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY pyproject.toml .
RUN pip install --no-cache-dir ".[dev]"

# Copy application code
COPY . .
RUN pip install --no-cache-dir -e .

# Create data directory
RUN mkdir -p /app/data/chromadb

# Expose API port
EXPOSE 8000

# Default: run the FastAPI server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
