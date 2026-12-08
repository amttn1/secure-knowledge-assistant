FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers \
    TOKENIZERS_PARALLELISM=false \
    ANONYMIZED_TELEMETRY=false

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheel index is primary so sentence-transformers does not pull the CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        -r requirements.txt \
    && python -c "import torch; assert torch.version.cuda is None, 'expected CPU PyTorch, got ' + torch.__version__; print('torch', torch.__version__)"

# Same loaders the app uses, so the cache layout matches runtime.
COPY src/config.py src/models.py src/
RUN python -c "from models import embedder, reranker; embedder(); reranker(); print('models cached')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1

COPY src src
COPY scripts/docker_entrypoint.py scripts/docker_entrypoint.py
COPY config/keys.yaml config/keys.yaml
COPY data/docs data/docs

EXPOSE 8000 8001

ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
CMD ["api"]
