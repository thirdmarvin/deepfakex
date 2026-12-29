FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-gpu.txt ./
RUN pip install --no-cache-dir -r requirements.txt timm opencv-python-headless

COPY src ./src
COPY gpu_worker ./gpu_worker

EXPOSE 8080
CMD ["uvicorn", "gpu_worker.server:app", "--host", "0.0.0.0", "--port", "8080"]
