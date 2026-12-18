# Docker image - CLEF eHealth 2027, Task 2: CRF filling

Image in which the submissions run on Codabench, based on `python:3.12-slim`. It is the same image as `lauzanella/partages-cu5b:py312-v2` (PARTAGES CU5b), under another name.

## Quick Start

**Docker Hub:**
```bash
docker pull lauzanella/clef-ehealth2027-crf:v1
```

## Usage in Codabench
```yaml
# competition.yaml
docker_image: lauzanella/clef-ehealth2027-crf:v1
```

## Installed Packages

- Python 3.12
- git, git-lfs
- numpy 2.2.6
- scipy 1.18.1
- pandas 2.3.3
- pyarrow 23.0.1
- scikit-learn 1.9.1
- matplotlib 3.11.2
- seaborn 0.13.2
- jsonschema 4.25.1
- bert_score 0.3.13
- torch 2.13.0
- torchaudio 2.11.0
- torchvision 0.28.0
- triton 3.7.1
- transformers 5.19.0
- tokenizers 0.23.3
- safetensors 0.8.0
- huggingface_hub 1.33.0
- datasets 5.0.1
- sentencepiece 0.2.3
- spacy 3.8.18
- peft 0.19.0
- trl 1.1.0
- bitsandbytes 0.50.2
- vllm 0.32.0
- nvidia-ml-py 13.595.45
- fastapi 0.136.0
- click 8.5.1
- python-dotenv 1.2.4
- six 1.17.0
- ninja 1.11.1.3

The image also has BERTScore and its model (`bert-base-multilingual-cased`), from PARTAGES. The CLEF scoring doesn't use them.

## Building and Pushing

```bash
cd codabench/CRF/dockerfile
docker build -t lauzanella/clef-ehealth2027-crf:v1 -f Dockerfile .
docker login
docker push lauzanella/clef-ehealth2027-crf:v1
```
