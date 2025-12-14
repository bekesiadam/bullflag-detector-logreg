FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2

# Copy source code and notebooks
COPY src/ src/
COPY notebook/ notebook/

# Create data directory (will be mounted from host)
RUN mkdir -p /app/data

# Make run script executable
RUN chmod +x src/run.sh || true

# Default command
CMD ["bash", "src/run.sh"]
