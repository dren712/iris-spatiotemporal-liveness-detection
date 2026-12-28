FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/app/.cache/torch \
    PORT=8000

WORKDIR /app

# curl for optional runtime checkpoint download; libglib2.0-0 for headless OpenCV stability
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache MobileNetV3-Small ImageNet weights for fast cold starts
RUN mkdir -p "$TORCH_HOME" && \
    python -c "from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights; mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)"

COPY . .

RUN chmod +x /app/start.sh && \
    mkdir -p data models app/static/uploads/students app/static/uploads/fake_attempts && \
    chmod -R 777 data models app/static/uploads /app/.cache

EXPOSE 8000
CMD ["/app/start.sh"]
