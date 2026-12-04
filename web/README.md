# Bangla subtitle demo

Upload a Bangla video or audio file (up to 15 minutes) and download an `.srt` subtitle file. It uses the released
model ([OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium)) and the same
path as the whole-recording evaluation of the paper (`pipeline/eval_longform.py`): Silero voice detection cuts the
audio into pieces of up to 25 s and each piece is decoded greedily. The forced aligner that built the evaluation split
(`src/bangla_asr/preprocessing/forced_align.py`, MMS_FA) then times every word, and the words are grouped into
subtitles of at most two lines of 42 characters and 7 seconds, cut at pauses and sentence ends (`backend/srt_utils.py`).
The text is exactly what the model wrote; alignment only sets the times.

| Part | Where | What |
|---|---|---|
| `frontend/` | Vercel (`asr.omikhan.com`) or the local server | One page, English and Bangla, no build step |
| `backend/app.py` | Modal (A10G GPU, scales to zero) | `POST /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/download`, `GET /health` |
| `backend/local_server.py` | this PC | The same API, and it serves the frontend too |
| `backend/pipeline.py` | both | Audio extraction, voice detection, transcription, word timing, SRT |
| `backend/live.py` | local server and `live_app.py` | Microphone captions over a WebSocket at `/live` |
| `backend/live_app.py` | Modal (L4 GPU, scales to zero) | The GPU server behind the public Live mode |

Uploaded videos are deleted as soon as their subtitles are made; only the `.srt` is kept.

The page header shows the server state from `GET /health`: green when a GPU is up (a file starts at once), amber
when it is asleep (the first file waits about a minute while Modal starts one), red when the API cannot be reached.

## Run it on your own GPU

Needs an NVIDIA GPU with about 4 GB free (it uses 3.2 GB), `python3` and `ffmpeg`. From the repository root:

```bash
web/run_local.sh
```

The first run builds `web/.venv-gpu` with CUDA PyTorch (about 3 GB, 5 to 10 minutes). It then prints the GPU it
found and starts the server. Open http://127.0.0.1:8000 when the log says `Uvicorn running`. On an RTX 3060 a 47 s clip takes
3 s from upload to `.srt` (the first file also loads the models;
the very first one downloads the 1.2 GB word aligner, about 3 minutes). Stop it with Ctrl+C. Without a GPU it still runs, slowly, on the CPU.

The model comes from `data/release/model` if that folder exists, otherwise from Hugging Face (downloaded once).
Set `BANGLA_ASR_MODEL` to use another checkpoint.

## Live captions

The local page has a Live mode next to the file upload. The browser turns the microphone into 16 kHz mono
little-endian float32 and sends a frame about every quarter second on a WebSocket at `/live`. The server runs
LocalAgreement-2 (`src/bangla_asr/streaming/local_agreement.py`) on the distilled 4-decoder model at
`checkpoints/modal/distill_k4-ct2` (or `data/release/model-ct2`, the v1.0 release, if that folder is missing)
and sends back the committed transcript plus the current draft. Prompting is off.
A phrase repeated five or more times in a row is cut to one (the repeat guard of `pipeline/stream_sim.py`).
A speech detector runs before each decode: audio after the last speech is never sent to the model, and a pause of
1.5 seconds ends the sentence. The leftover after the last word is not decoded a second time when it is under 1 second.
Without these the model writes invented words in silence.

On asr.omikhan.com the page opens in Live mode and uses the GPU server of `backend/live_app.py`. It starts when the page is opened, from a memory snapshot
(5 to 14 s in our tests), and stops 3 minutes after the last use. Two people can use it at once, 10 minutes per session,
6 hours per month in total (`MONTH_S`). Audio is not stored. Deploy from the repository root:

```bash
MODAL_PROFILE=<account> PYTHONUTF8=1 .venv/Scripts/modal.exe deploy web/backend/live_app.py
```

`ASR_LIVE_MODEL` points at another CTranslate2 folder, and `ASR_LIVE_CHUNK_S` changes the chunk
(default 1 second). Decoding uses float16 on a GPU and int8 on the CPU.

## Deploy

Backend, from the repository root (Modal CLI logged in to the account that owns the app):

```bash
.venv/bin/modal deploy web/backend/app.py
```

Frontend: `frontend/` is a static folder. On any public host (Vercel, a custom domain) the page calls the Modal URL in
`script.js` (`MODAL_API`); on localhost it calls its own origin. Set `window.ASR_API_BASE` before `script.js` loads to point it elsewhere.
