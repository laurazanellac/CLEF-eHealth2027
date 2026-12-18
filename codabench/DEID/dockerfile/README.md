# Docker image - CLEF eHealth 2027, Task 1: De-identification

Image in which the submissions run on Codabench, based on `python:3.12-slim`. It is the same image as `lauzanella/partages-cu1:py312-v2` (PARTAGES CU1), under another name.

## Quick Start

**Docker Hub:**
```bash
docker pull lauzanella/clef-ehealth2027-deid:v1
```

## Usage in Codabench
```yaml
# competition.yaml
docker_image: lauzanella/clef-ehealth2027-deid:v1
```

## Installed Packages

- Python 3.12
- git, git-lfs
- numpy 2.4.6
- pandas 2.3.3
- pyarrow 24.0.0
- matplotlib 3.10.7
- seaborn 0.13.2
- jsonschema 4.25.1
- scikit-learn 1.7.2
- torch 2.10.0
- triton 3.6.0
- transformers 5.10.0
- tokenizers 0.22.2
- safetensors 0.8.0
- huggingface_hub 1.18.0
- datasets 4.6.1
- accelerate 1.13.0
- peft 0.19.1
- trl 0.27.0
- bitsandbytes 0.49.2
- unsloth 2026.11.3
- spacy 3.8.16
- edsnlp[ml] 0.22.0
- foldedtensor 0.4.0
- rich-logger 0.3.2
- sentencepiece 0.2.1
- tqdm 4.67.3
- mistralai 3.7.0
- protobuf 6.33.5

`git-lfs` is required so that model repositories referenced via `MODEL_NAME_OR_PATH`
(a git URL) are cloned with their actual LFS-tracked weight files instead of
pointer stubs.

## Building and Pushing

```bash
cd codabench/DEID/dockerfile
docker build -t lauzanella/clef-ehealth2027-deid:v1 -f Dockerfile .
docker login
docker push lauzanella/clef-ehealth2027-deid:v1
```
