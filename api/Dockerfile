FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.115.* \
    "uvicorn[standard]" \
    qdrant-client==1.12.* \
    sentence-transformers==3.3.* \
    httpx

COPY . /app

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
