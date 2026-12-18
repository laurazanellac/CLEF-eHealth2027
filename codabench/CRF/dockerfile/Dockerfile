# Docker Hub: https://hub.docker.com/repository/docker/lauzanella/clef-ehealth2027-crf/general
# Tag: v1, the same image as lauzanella/partages-cu5b:py312-v2 (hence the labels below)
#
# Package set mirrors the "Cas d'usage 5.b" column of
# PARTAGES_Cas d'usage_Recensement_bibliotheques.


FROM python:3.12-slim

LABEL org.opencontainers.image.title="Codabench PARTAGES CU5b Docker Image"
LABEL org.opencontainers.image.description="Docker image for the PARTAGES CU5b competition on Codabench"
LABEL org.opencontainers.image.authors="Laura Zanella"
LABEL org.opencontainers.image.source="https://hub.docker.com/repository/docker/lauzanella/partages-cu5b/general"

RUN apt-get update && \
    apt-get upgrade -y && \
    # gcc and libc6-dev: triton compiles its GPU launcher in C when vLLM starts
    apt-get install -y --no-install-recommends git git-lfs gcc libc6-dev && \
    rm -rf /var/lib/apt/lists/* && \
    git lfs install && \
    pip install --no-cache-dir --default-timeout=180 --retries 10 \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    numpy==2.2.6 \
    scipy==1.18.1 \
    pandas==2.3.3 \
    pyarrow==23.0.1 \
    scikit-learn==1.9.1 \
    matplotlib==3.11.2 \
    seaborn==0.13.2 \
    jsonschema==4.25.1 \
    bert_score==0.3.13 \
    torch==2.13.0+cu126 \
    torchaudio==2.11.0+cu126 \
    torchvision==0.28.0+cu126 \
    triton==3.7.1 \
    transformers==5.19.0 \
    tokenizers==0.23.3 \
    safetensors==0.8.0 \
    huggingface_hub==1.33.0 \
    datasets==5.0.1 \
    sentencepiece==0.2.3 \
    spacy==3.8.18 \
    peft==0.19.0 \
    trl==1.1.0 \
    bitsandbytes==0.50.2 \
    vllm==0.32.0 \
    nvidia-ml-py==13.595.45 \
    fastapi==0.136.0 \
    click==8.5.1 \
    python-dotenv==1.2.4 \
    six==1.17.0 \
    ninja==1.11.1.3

# Scoring models, so scoring never downloads anything
ENV SCORING_HF_CACHE=/opt/hf_scoring_cache

RUN python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('google-bert/bert-base-multilingual-cased', cache_dir='$SCORING_HF_CACHE', \
    allow_patterns=['*.json', '*.txt', 'model.safetensors'])" && \
    ln -s models--google-bert--bert-base-multilingual-cased \
        $SCORING_HF_CACHE/models--bert-base-multilingual-cased && \
    chmod -R a+rX $SCORING_HF_CACHE

WORKDIR /app
