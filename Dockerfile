FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fraudops fraudops
RUN useradd --create-home app && chown app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "fraudops.service:app", "--host", "0.0.0.0", "--port", "8000"]
