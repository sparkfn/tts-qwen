# Single-stage build using official PyTorch 2.16 runtime (CUDA 13.4) matching
# kbn-004 driver 615.71.09 / CUDA 13.4 (~3.5 GB compressed vs ~14 GB devel).
FROM docker.io/pytorch/pytorch:2.16.0-cuda13.4-cudnn9-runtime@sha256:9a588af2f78f39f850f6e693a3740284405e287a3dd1d68e5bc7f72b2cd0f297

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

# Install system dependencies (g++ required by TorchInductor C++ codegen)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git g++ libsndfile1 ffmpeg sox rubberband-cli libjemalloc2 libopus-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (Ubuntu 24.04 system Python 3.12 requires PEP 668 override)
ENV PIP_BREAK_SYSTEM_PACKAGES=1
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# PyTorch 2.16 bundles native FlashAttention-2 SDPA kernels, so external
# flash-attn wheels are disabled by default (avoids ABI/CUDA mismatches).
ARG INSTALL_FLASH_ATTN=false
ARG FLASH_ATTN_WHEEL_URL=""
RUN if [ "$INSTALL_FLASH_ATTN" = "true" ] && [ -n "$FLASH_ATTN_WHEEL_URL" ]; then \
      pip install --no-cache-dir "$FLASH_ATTN_WHEEL_URL"; \
    else \
      echo "Building without external flash-attn; runtime will use PyTorch 2.16 native SDPA"; \
    fi

# Quantization support: torchao 0.18.0 for INT8/FP8 weight-only quantization
# on PyTorch 2.16; bitsandbytes kept optional for legacy QUANTIZE=int8.
RUN pip install --no-cache-dir "torchao==0.18.0" \
    && (pip install --no-cache-dir "bitsandbytes==0.49.2" || true)

# Streaming TTS fork (wip/experimental) — MUST be last pip install to override
# qwen-tts==0.1.1 from requirements.txt. Adds stream_generate_voice_clone(),
# fast codebook predictor, manual codebook CUDA graph capture, and GPU-resident
# repetition penalty.
RUN pip install --no-cache-dir --no-deps --force-reinstall \
    "qwen-tts @ git+https://github.com/rekuenkdr/Qwen3-TTS-streaming.git@65a29b4486845b4685cdebae3e83eb9482c3eafe"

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
