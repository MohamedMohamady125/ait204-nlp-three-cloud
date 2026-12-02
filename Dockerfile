FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r api/requirements.txt

# Bake the zero-shot baseline into the image (no runtime HF download).
ENV HF_HOME=/app/hf-cache
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('typeform/distilbert-base-uncased-mnli')"

# The fine-tuned checkpoint is published as a GitHub release asset
# (too large for the git tree). Downloaded at build time.
ARG CHECKPOINT_URL=https://github.com/MohamedMohamady125/ait204-nlp-three-cloud/releases/download/v1.0/finetuned.tar.gz
RUN mkdir -p models && curl -fsSL "$CHECKPOINT_URL" | tar -xz -C models

COPY shared/ shared/
COPY api/ api/

ENV PYTHONUNBUFFERED=1
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
