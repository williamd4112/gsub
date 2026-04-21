# Example Dockerfile for gpuq
# This image has all system dependencies pre-installed,
# so jobs can start quickly without apt-get.
#
# Usage:
#   docker build -t gcr.io/my-project/trainer:latest .
#   docker push gcr.io/my-project/trainer:latest
#   gpuq submit --image gcr.io/my-project/trainer:latest -- python train.py

FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

# Install system packages
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    python3 \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip install --no-cache-dir \
    torch \
    torchvision \
    numpy \
    pandas \
    scikit-learn \
    pyyaml \
    tensorboard \
    tqdm

# Set working directory (will be overridden at runtime to /workspace)
WORKDIR /workspace

# Default command (overridden at runtime)
ENTRYPOINT []
CMD ["/bin/bash"]
