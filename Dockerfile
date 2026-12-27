# Single-stage build using devel image — ensures flash-attn compiles
# against the same PyTorch it runs with (no ABI mismatch).
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

WORKDIR /app

# Python runtime tuning
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# CUDA memory allocator tuning — reduce fragmentation for shared GPU
ENV PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512"
ENV TOKENIZERS_PARALLELISM=false

# Limit CPU thread spawning — GPU does the heavy work, excess threads just contend
ENV OMP_NUM_THREADS=2
ENV MKL_NUM_THREADS=2

# jemalloc replaces ptmalloc2 to reduce RSS bloat from arena fragmentation
ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
ENV MALLOC_CONF=background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git libsndfile1 ffmpeg sox rubberband-cli libjemalloc2 libopus-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# FlashAttention 2 is an optional optimization. The runtime automatically falls
# back to PyTorch SDPA when it is absent. Default to the official prebuilt
# v2.7.4.post1 wheel matching pytorch:2.6.0-cuda12.4 (cp311, cxx11abiFALSE) so
# sm_86/sm_89 GPUs get FlashAttention 2 without a long CPU compile.
# (v2.8.3* cu12torch2.6cxx11abiFALSE wheels are misbuilt with cxx11abi=TRUE;
#  see Dao-AILab/flash-attention#3355.)
ARG INSTALL_FLASH_ATTN=true
ARG FLASH_ATTN_WHEEL_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
ARG TORCH_CUDA_ARCH_LIST="8.6;8.9"
RUN if [ "$INSTALL_FLASH_ATTN" = "true" ]; then \
      pip install --no-cache-dir "$FLASH_ATTN_WHEEL_URL"; \
    else \
      echo "Building without FlashAttention; runtime will use SDPA"; \
    fi

# Optional quantization (bitsandbytes for int8 only; torchao==0.16.0 removed
# because it is incompatible with torch==2.6.0+cu124 and logs startup errors).
RUN pip install --no-cache-dir "bitsandbytes==0.49.2" || true

# Streaming TTS fork — MUST be last pip install to override qwen-tts==0.1.1
# from requirements.txt. Adds stream_generate_voice_clone() method.
# No || true — this is required, fail the build if it doesn't install.
RUN pip install --no-cache-dir --no-deps --force-reinstall \
    "qwen-tts @ git+https://github.com/rekuenkdr/Qwen3-TTS-streaming.git@b8db6ff1cebc0d6554cf0977045850bcc796b383"

# Copy application
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
COPY server.py /app/server.py
COPY gateway.py /app/gateway.py
COPY worker.py /app/worker.py
COPY voices/ /app/voices/

EXPOSE 8000

CMD if [ "${GATEWAY_MODE:-false}" = "true" ]; then \
      exec uvicorn gateway:app --host 0.0.0.0 --port 8000 --loop uvloop --http httptools --no-access-log; \
    else \
      exec /app/docker-entrypoint.sh uvicorn server:app --host 0.0.0.0 --port 8000 --loop uvloop --http httptools --no-access-log --timeout-keep-alive 65; \
    fi
