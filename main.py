"""
Vatelis Real-Time Transcription Service
FastAPI + faster-whisper streaming WebSocket endpoint

Optimized for LOW LATENCY on CPU:
- Uses 'tiny' model for streaming (fastest possible)
- Only transcribes the latest 3s context window (NOT the entire buffer)
- Auto-stops on 1.5s of silence
- Text stabilization: locked prefix + only sends new suffix
- Final pass uses 'small' model for better accuracy
"""

import asyncio
import base64
import json
import logging
import os
import time
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("transcription")

app = FastAPI(title="Vatelis Transcription Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Configuration ──────────────────────────────────────────────────────────
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")
FINAL_MODEL_SIZE = os.getenv("WHISPER_FINAL_MODEL", "small")
SAMPLE_RATE = 16000
CHUNK_MS = 400
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)
# Context window: only transcribe last N seconds (keeps it FAST)
CONTEXT_SECONDS = 3
CONTEXT_SAMPLES = SAMPLE_RATE * CONTEXT_SECONDS
ENERGY_THRESHOLD = 150.0
TRANSCRIBE_INTERVAL_MS = 300
# Auto-stop after this many seconds of silence
AUTO_STOP_SILENCE_S = 1.5

# ─── Model Loading ────────────────────────────────────────────────────────────
logger.info(f"Loading faster-whisper streaming model: {MODEL_SIZE}")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
logger.info(f"Streaming model loaded ({MODEL_SIZE}).")

final_model: Optional[WhisperModel] = None
if FINAL_MODEL_SIZE != MODEL_SIZE:
    logger.info(f"Loading final-refinement model: {FINAL_MODEL_SIZE}")
    final_model = WhisperModel(FINAL_MODEL_SIZE, device="cpu", compute_type="int8")
    logger.info(f"Final model loaded ({FINAL_MODEL_SIZE}).")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def pcm_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw int16 PCM bytes to float32 normalized [-1, 1]."""
    arr = np.frombuffer(pcm_bytes, dtype=np.int16)
    return arr.astype(np.float32) / 32768.0


def has_speech(audio: np.ndarray, threshold: float = ENERGY_THRESHOLD) -> bool:
    """Simple energy-based voice activity detection."""
    if audio.size == 0:
        return False
    energy = np.abs(audio).mean() * 32768.0
    return energy > threshold


# ─── Session State ────────────────────────────────────────────────────────────

class TranscriptionSession:
    def __init__(self, websocket: WebSocket):
        self.ws = websocket
        # Full buffer for final transcription
        self.full_buffer = np.array([], dtype=np.float32)
        # Rolling context window for streaming transcription (small!)
        self.context_buffer = np.array([], dtype=np.float32)
        # Text stabilization
        self.locked_text = ""      # Text that is stable and won't change
        self.unstable_text = ""    # Latest partial that may still change
        self.same_count = 0        # How many times same text appeared
        self.last_transcribe_time = 0.0
        # VAD / auto-stop
        self.last_speech_time: Optional[float] = None
        self.has_ever_spoken = False
        self.running = True
        self._transcribe_lock = asyncio.Lock()
        self._finalizing = False

    async def run(self):
        """Main loop: receives audio, transcribes, sends partials."""
        try:
            while self.running and not self._finalizing:
                try:
                    msg = await asyncio.wait_for(
                        self.ws.receive_text(), timeout=0.05
                    )
                    data = json.loads(msg)
                    mtype = data.get("type")

                    if mtype == "audio_chunk":
                        await self._handle_chunk(data.get("data", ""))
                    elif mtype == "stop":
                        await self._finalize()
                        return
                    elif mtype == "ping":
                        await self.ws.send_json({"type": "pong"})

                except asyncio.TimeoutError:
                    # No message; check auto-stop and try periodic transcription
                    if self._should_auto_stop():
                        logger.info("Auto-stopping due to silence")
                        await self._finalize()
                        return
                    await self._try_transcribe()

        except WebSocketDisconnect:
            logger.info("Client disconnected")
        except Exception as e:
            logger.error(f"Session error: {e}")

    def _should_auto_stop(self) -> bool:
        """Check if we should auto-stop due to silence."""
        if not self.has_ever_spoken:
            return False
        if self.last_speech_time is None:
            return False
        silence_duration = time.time() - self.last_speech_time
        return silence_duration >= AUTO_STOP_SILENCE_S

    async def _handle_chunk(self, b64_data: str):
        """Decode and append incoming audio chunk."""
        if self._finalizing:
            return
        try:
            pcm = base64.b64decode(b64_data)
            chunk = pcm_to_float32(pcm)

            # Append to full buffer (for final pass)
            self.full_buffer = np.concatenate((self.full_buffer, chunk))

            # Append to context window (for streaming), trim to max
            self.context_buffer = np.concatenate((self.context_buffer, chunk))
            if self.context_buffer.size > CONTEXT_SAMPLES:
                self.context_buffer = self.context_buffer[-CONTEXT_SAMPLES:]

            # VAD
            if has_speech(chunk):
                self.last_speech_time = time.time()
                self.has_ever_spoken = True

            # Check auto-stop
            if self._should_auto_stop():
                logger.info("Auto-stopping due to silence")
                await self._finalize()
                return

            await self._try_transcribe()

        except Exception as e:
            logger.error(f"Chunk error: {e}")

    async def _try_transcribe(self):
        """Run transcription on the context window only (fast)."""
        if self._finalizing:
            return
        now = time.time()
        if (now - self.last_transcribe_time) < (TRANSCRIBE_INTERVAL_MS / 1000):
            return
        if self.context_buffer.size < CHUNK_SAMPLES:
            return

        # Prevent concurrent transcriptions
        if self._transcribe_lock.locked():
            return

        async with self._transcribe_lock:
            self.last_transcribe_time = now

            try:
                # Transcribe ONLY the context window
                segments, _ = model.transcribe(
                    self.context_buffer,
                    beam_size=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                )
                text = " ".join([s.text.strip() for s in segments]).strip()

                if not text:
                    return

                # Text stabilization: if same text appears 2+ times, lock it
                full_text = self.locked_text + " " + text if self.locked_text else text

                if text == self.unstable_text:
                    self.same_count += 1
                    if self.same_count >= 2:
                        # This text is stable — lock it
                        self.locked_text = full_text.strip()
                        self.unstable_text = ""
                        self.same_count = 0
                else:
                    self.unstable_text = text
                    self.same_count = 0

                # Send the combined text (locked + unstable)
                display_text = full_text.strip()
                if display_text:
                    await self._safe_send({
                        "type": "partial",
                        "text": display_text,
                    })

            except Exception as e:
                logger.error(f"Transcription error: {e}")

    async def _finalize(self):
        """Run final transcription on the FULL buffer with better model."""
        if self._finalizing:
            return
        self._finalizing = True
        self.running = False

        if self.full_buffer.size == 0:
            await self._safe_send({"type": "final", "text": ""})
            return

        try:
            use_model = final_model if final_model else model
            segments, _ = use_model.transcribe(
                self.full_buffer,
                beam_size=3,
                temperature=0.0,
                condition_on_previous_text=True,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 300,
                },
            )
            text = " ".join([s.text.strip() for s in segments]).strip()
            await self._safe_send({"type": "final", "text": text})
        except Exception as e:
            logger.error(f"Final transcription error: {e}")
            # Fall back to last known text
            fallback = (self.locked_text + " " + self.unstable_text).strip()
            await self._safe_send({"type": "final", "text": fallback})

    async def _safe_send(self, data: dict):
        """Send JSON to WebSocket, ignoring errors if already closed."""
        try:
            await self.ws.send_json(data)
        except Exception:
            pass  # WebSocket may already be closed


# ─── WebSocket Endpoint ───────────────────────────────────────────────────────

@app.websocket("/ws/transcribe")
async def transcribe_websocket(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection accepted")
    session = TranscriptionSession(websocket)
    await session.run()


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_SIZE}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("TRANSCRIPTION_PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)
