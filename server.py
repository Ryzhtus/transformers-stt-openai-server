from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoFeatureExtractor
import torch
import librosa
import io
import tempfile
import os
from typing import Optional
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Speech-to-Text API", version="1.0.0")

# Global variables to store the model
model = None
tokenizer = None
extractor = None

generation_params = {
    "max_new_tokens": 32768,  # Increased for longer transcriptions
    "do_sample": True,
    "top_p": 0.9,
    "top_k": 50,
    "temperature": 0.2,
}


@app.on_event("startup")
async def load_model():
    """Load the model once at startup"""
    global model, tokenizer, extractor
    
    print("Loading Borealis model...")
    model = AutoModelForCausalLM.from_pretrained("Vikhrmodels/Borealis", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("Vikhrmodels/Borealis")
    extractor = AutoFeatureExtractor.from_pretrained("Vikhrmodels/Borealis")
    
    model.eval()
    
    # Use CUDA if available, otherwise CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    print(f"Model loaded successfully on {device}")


class TranscriptionResponse(BaseModel):
    text: str


class VerboseTranscriptionResponse(BaseModel):
    task: str
    language: str
    duration: float
    text: str


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    model_name: str = Form(default="borealis", alias="model"),
    language: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: Optional[float] = Form(default=0.2),
):
    """
    OpenAI-compatible endpoint for audio transcription.
    
    Transcribes audio into the input language.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        # Read the uploaded file
        audio_bytes = await file.read()
        
        # Save to a temporary file since librosa needs a file path
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name
        
        try:
            # Load audio with librosa
            waveform, sr = librosa.load(temp_path, sr=16_000)
            
            # Get audio duration
            duration = len(waveform) / sr
            
            # Process audio with feature extractor
            proc = extractor(
                waveform,
                sampling_rate=sr,
                padding="max_length",
                max_length=480_000,
                return_attention_mask=True,
                return_tensors="pt",
            )
            
            # Move to the same device as the model
            device = next(model.parameters()).device
            mel = proc.input_features.squeeze(0).to(device)
            att_mask = proc.attention_mask.squeeze(0).to(device)
            
            # Update generation params with temperature if provided
            gen_params = generation_params.copy()
            if temperature is not None:
                gen_params["temperature"] = temperature
            
            # Generate transcription
            with torch.inference_mode():
                transcript = model.generate(mel=mel, att_mask=att_mask, **gen_params)
            
            # The transcript might be a list or need decoding
            if isinstance(transcript, list) and len(transcript) > 0:
                text = transcript[0]
            elif isinstance(transcript, torch.Tensor):
                # If it's tokens, decode them
                text = tokenizer.decode(transcript[0], skip_special_tokens=True)
            else:
                text = str(transcript)
            
            # Return response based on format
            if response_format == "json":
                return JSONResponse(content={"text": text})
            elif response_format == "verbose_json":
                return JSONResponse(content={
                    "task": "transcribe",
                    "language": language or "unknown",
                    "duration": duration,
                    "text": text
                })
            elif response_format == "text":
                return text
            else:
                return JSONResponse(content={"text": text})
                
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
                
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")


@app.get("/v1/models")
async def list_models():
    """
    OpenAI-compatible endpoint to list available models.
    """
    return {
        "object": "list",
        "data": [
            {
                "id": "borealis",
                "object": "model",
                "created": 1677610602,
                "owned_by": "vikhrmodels",
            }
        ]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

