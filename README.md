# Speech-to-Text Server

An OpenAI API-compatible server for the Vikhrmodels/Borealis speech-to-text model, built with FastAPI.

## Features

- 🚀 OpenAI-compatible API endpoints
- 🔥 Model loaded once at startup (stays in memory)
- ⚡ FastAPI for high performance
- 🎯 CUDA support (automatically falls back to CPU)
- 📝 Multiple response formats (json, verbose_json, text)
- 🐳 Docker & Docker Compose support

## Quick Start with Docker (Recommended)

### CPU-only

```bash
docker-compose up -d
```

### With GPU (NVIDIA)

```bash
# Make sure you have nvidia-docker installed
docker-compose -f docker-compose.gpu.yml up -d
```

The server will be available at `http://localhost:8000`

To view logs:
```bash
docker-compose logs -f
```

To stop:
```bash
docker-compose down
```

## Installation (Without Docker)

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Start the server (without Docker)

```bash
python server.py
```

The server will start on `http://0.0.0.0:8000`

### Using the API

#### Transcribe audio (OpenAI-compatible)

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F "file=@your_audio.wav" \
  -F "model=borealis"
```

With optional parameters:

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F "file=@your_audio.mp3" \
  -F "model=borealis" \
  -F "response_format=verbose_json" \
  -F "temperature=0.2"
```

#### Response formats

- `json` (default): Returns `{"text": "transcription"}`
- `verbose_json`: Returns detailed info including duration, language, task
- `text`: Returns plain text transcription

#### List available models

```bash
curl http://localhost:8000/v1/models
```

#### Health check

```bash
curl http://localhost:8000/health
```

### Python Client Example

```python
import requests

# Transcribe audio
with open("audio.wav", "rb") as f:
    response = requests.post(
        "http://localhost:8000/v1/audio/transcriptions",
        files={"file": f},
        data={"model": "borealis"}
    )
    
print(response.json()["text"])
```

### OpenAI Python Library Compatible

You can also use this with OpenAI's Python client by pointing it to your local server:

```python
from openai import OpenAI

client = OpenAI(
    api_key="not-needed",
    base_url="http://localhost:8000/v1"
)

with open("audio.wav", "rb") as audio_file:
    transcript = client.audio.transcriptions.create(
        model="borealis",
        file=audio_file
    )
    
print(transcript.text)
```

## API Endpoints

### POST `/v1/audio/transcriptions`

Transcribes audio into text.

**Parameters:**
- `file` (required): Audio file to transcribe
- `model` (required): Model ID (use "borealis")
- `language` (optional): Input language
- `prompt` (optional): Optional text to guide the model
- `response_format` (optional): Format of response (json, verbose_json, text)
- `temperature` (optional): Sampling temperature (default: 0.2)

### GET `/v1/models`

Lists available models.

### GET `/health`

Health check endpoint.

## Notes

- The model is loaded once at startup and kept in memory for fast inference
- Automatically uses GPU (CUDA) if available, otherwise falls back to CPU
- Supports various audio formats (wav, mp3, etc.) thanks to librosa
- Audio is automatically resampled to 16kHz as required by the model

## Requirements

### For Docker
- Docker 20.10+
- Docker Compose 2.0+
- For GPU: NVIDIA Docker runtime ([nvidia-docker](https://github.com/NVIDIA/nvidia-docker))

### For Local Installation
- Python 3.10+
- CUDA-capable GPU (optional, but recommended for better performance)

## Docker Details

### Model Caching
The Docker setup includes a persistent volume for HuggingFace model cache. This means:
- First startup: Downloads the model (~2-5 minutes)
- Subsequent restarts: Model loads from cache (much faster)

### GPU Support
To use GPU with Docker, ensure you have:
1. NVIDIA GPU drivers installed
2. NVIDIA Container Toolkit installed
3. Docker configured to use the NVIDIA runtime

Test GPU availability:
```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

### Building and Running

Build the image:
```bash
docker-compose build
```

Run in foreground (see logs):
```bash
docker-compose up
```

Run in background (detached):
```bash
docker-compose up -d
```

