from pathlib import Path
import re
import sys
from uuid import uuid4

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[3]
OPENVOICE_REPO = Path.home() / "OpenVoiceRuntime"
sys.path.insert(0, str(OPENVOICE_REPO))

from openvoice import se_extractor
from openvoice.api import ToneColorConverter
from melo.api import TTS


CHECKPOINTS = ROOT / "voice_models" / "checkpoints_v2"
OUTPUT_DIR = ROOT / "data" / "generated_audio"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

converter_dir = CHECKPOINTS / "converter"
converter = ToneColorConverter(
    str(converter_dir / "config.json"),
    device=DEVICE
)
converter.load_ckpt(str(converter_dir / "checkpoint.pth"))

tts = TTS(language="EN_NEWEST", device=DEVICE)
speaker_ids = tts.hps.data.spk2id
speaker_keys = list(speaker_ids.keys())

if not speaker_keys:
    raise RuntimeError("MeloTTS did not provide any speaker IDs.")

speaker_key = speaker_keys[0]
speaker_file_key = speaker_key.lower().replace("_", "-")

source_se_path = (
    CHECKPOINTS
    / "base_speakers"
    / "ses"
    / f"{speaker_file_key}.pth"
)

if not source_se_path.exists():
    raise FileNotFoundError(f"Base speaker embedding not found: {source_se_path}")

source_se = torch.load(source_se_path, map_location=DEVICE)

app = FastAPI(title="AURA OpenVoice Service")


class SynthesizeRequest(BaseModel):
    company_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=3000)


@app.get("/")
def home():
    return {"message": "AURA OpenVoice service is running"}


@app.post("/synthesize")
def synthesize(request: SynthesizeRequest):
    company_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        request.company_id.strip()
    ).lower()

    if not company_id:
        raise HTTPException(status_code=400, detail="Invalid company_id")

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    reference = ROOT / "data" / "voices" / company_id / "reference.wav"
    if not reference.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Reference voice not found for company: {company_id}"
        )

    file_id = uuid4().hex
    base_audio = OUTPUT_DIR / f"{company_id}_{file_id}_base.wav"
    final_audio = OUTPUT_DIR / f"{company_id}_{file_id}.wav"

    try:
        target_se, _ = se_extractor.get_se(
            str(reference),
            converter,
            vad=True
        )

        tts.tts_to_file(
            text,
            speaker_ids[speaker_key],
            str(base_audio),
            speed=1.0
        )

        converter.convert(
            audio_src_path=str(base_audio),
            src_se=source_se,
            tgt_se=target_se,
            output_path=str(final_audio),
            message="@AURA"
        )

        if not final_audio.exists():
            raise RuntimeError("OpenVoice did not create the output audio file.")

        return FileResponse(
            path=final_audio,
            media_type="audio/wav",
            filename=final_audio.name
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Voice generation failed: {exc}"
        )
    finally:
        if base_audio.exists():
            base_audio.unlink()