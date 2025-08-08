# Use slim Python image
FROM python:3.11-slim

WORKDIR /app

# System deps (build tools are handy for some wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code + model artifacts
COPY app ./app
COPY models ./models

# Env (adjust extension if your file is .pkl)
ENV MODEL_PATH=models/attrition_lr_smote.joblib \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
