# Docker Hub: https://hub.docker.com/repository/docker/lauzanella/clef-ehealth2027-deid/general
# Tag: v1, the same image as lauzanella/partages-cu1:py312-v2 (hence the labels below)
#
# Package set mirrors the "Cas d'usage 1" column of
# PARTAGES_Cas d'usage_Recensement_bibliotheques.


FROM python:3.12-slim

LABEL org.opencontainers.image.title="Codabench PARTAGES CU1 Docker Image"
LABEL org.opencontainers.image.description="Docker image for the PARTAGES CU1 competition on Codabench"
LABEL org.opencontainers.image.authors="Laura Zanella"
LABEL org.opencontainers.image.source="https://hub.docker.com/repository/docker/lauzanella/partages-cu1/general"

RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends git git-lfs gcc g++ libc6-dev && \
    rm -rf /var/lib/apt/lists/* && \
    git lfs install && \
    pip install --no-cache-dir --default-timeout=180 --retries 10 \
    numpy==2.4.6 \
    pandas==2.3.3 \
    pyarrow==24.0.0 \
    matplotlib==3.10.7 \
    seaborn==0.13.2 \
    jsonschema==4.25.1 \
    scikit-learn==1.7.2 \
    torch==2.10.0 \
    triton==3.6.0 \
    transformers==5.10.0 \
    tokenizers==0.22.2 \
    safetensors==0.8.0 \
    huggingface_hub==1.18.0 \
    datasets==4.6.1 \
    accelerate==1.13.0 \
    peft==0.19.1 \
    trl==0.27.0 \
    bitsandbytes==0.49.2 \
    unsloth==2026.11.3 \
    spacy==3.8.16 \
    edsnlp[ml]==0.22.0 \
    foldedtensor==0.4.0 \
    rich-logger==0.3.2 \
    sentencepiece==0.2.1 \
    tqdm==4.67.3 \
    mistralai==3.7.0 \
    protobuf==6.33.5

RUN pip install --no-cache-dir --no-deps fsspec==2026.6.0

WORKDIR /app
