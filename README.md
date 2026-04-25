# Vatelis Real-Time Transcription Service

FastAPI + faster-whisper streaming WebSocket microservice for live voice-to-text.

## Architecture

- **Frontend** (`ChatPanel.svelte`) captures mic audio via Web Audio API, resamples to 16kHz mono, and streams 500ms PCM chunks over WebSocket.
- **This Service** receives audio, runs incremental transcription with `faster-whisper`, and streams partial text back continuously.
- **On stop**, the service runs a final refinement pass and returns the cleaned transcript.

## Setup

```bash
# 1. Create a Python virtual environment
cd VatelisTranscription
python -m venv venv

# 2. Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the service
python main.py
```

The service starts on **port 8001** by default.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `small` | Primary streaming model (tiny/base/small/medium/large) |
| `WHISPER_FINAL_MODEL` | `medium` | Final refinement model (optional, same as primary if not set) |
| `TRANSCRIPTION_PORT` | `8001` | HTTP/WebSocket listen port |

## WebSocket Protocol

Connect to `ws://localhost:8001/ws/transcribe`

### Client → Server messages

```json
{"type": "audio_chunk", "data": "<base64-int16-pcm>"}
{"type": "stop"}
```

### Server → Client messages

**Partial transcription (while speaking):**
```json
{
  "type": "partial",
  "text": "hello world",
  "diff": "world",
  "locked": "hello",
  "is_speaking": true
}
```

**Final transcription (after stop):**
```json
{
  "type": "final",
  "text": "Hello world, how are you?"
}
```

## Performance Tuning

- **GPU**: Set `device="cuda"` in `WhisperModel()` in `main.py` for dramatically faster inference.
- **Model size**: `small` is the sweet spot for latency vs accuracy on CPU. `tiny` for lowest latency, `medium` for higher accuracy.
- **Chunk size**: 500ms chunks are already aggressive. Lower = more responsive but more CPU load.
- **Quantization**: `int8` compute type is used by default. `float16` on GPU for better accuracy.

## Troubleshooting

- **"No module named faster_whisper"**: Run `pip install -r requirements.txt` in your activated venv.
- **First transcription is slow**: The model loads on first chunk. Initial delay is normal (2-5s on CPU).
- **WebSocket disconnects immediately**: Check that the service is running on port 8001 and `VITE_TRANSCRIPTION_URL` in the frontend `.env` points to the correct URL.
