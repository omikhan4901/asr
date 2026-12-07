---
language:
- bn
license: apache-2.0
base_model: OmiKhan/bangla-asr-whisper-medium
pipeline_tag: automatic-speech-recognition
library_name: ctranslate2
tags:
- whisper
- faster-whisper
- ctranslate2
- bangla
- bengali
- speech-recognition
---

# Bangla ASR: Whisper-medium in CTranslate2 (2.8× faster)

The same model as [OmiKhan/bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium),
converted to [CTranslate2](https://github.com/OpenNMT/CTranslate2) so it runs with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). The weights are not retrained. Only the engine
that runs them changes.

- **Speed:** 2.8× faster than the original on an RTX 3060, one clip at a time (1 minute of audio in 5.3 s instead of 14.9 s).
- **Accuracy:** no significant change on three of four test sets, and +0.62 WER points on FLEURS (details below).

## Other versions

| Model | What it is | 1 min of audio (RTX 3060) | WER, DL Sprint eval |
|---|---|---:|---:|
| [bangla-asr-whisper-medium](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium) | The full model, standard format | 14.9 s | 11.17 |
| **This model** | The same model in CTranslate2 | **5.3 s** | **11.33** |
| [bangla-asr-whisper-medium-distil](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-distil) | Smaller model: 4 of 24 decoder layers | 3.2 s | 12.27 |
| [bangla-asr-whisper-medium-live-ct2](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium-live-ct2) | The model behind our live captions, in CTranslate2 | 1.7 s | 13.02 |

## Use

```python
import librosa
from faster_whisper import WhisperModel

audio, _ = librosa.load("clip.wav", sr=16000, mono=True)  # 16 kHz mono samples

model = WhisperModel("OmiKhan/bangla-asr-whisper-medium-ct2", device="cuda", compute_type="float16")
model.max_length = 880  # needed: see "Long transcripts" below

segments, _ = model.transcribe(
    audio, language="bn", task="transcribe", beam_size=1, temperature=0.0,
    without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
)
print(" ".join(s.text.strip() for s in segments))
```

Tested with faster-whisper 1.2.1, ctranslate2 4.9.1 and librosa on Windows with an RTX 3060. Two setup notes:
- **Load the audio yourself** (as above). faster-whisper 1.2.1 cannot open files with PyAV 19 (`open() got an
  unexpected keyword argument 'metadata_errors'`); passing samples avoids this.
- **GPU libraries.** ctranslate2 needs CUDA 12 cuBLAS and cuDNN 9. If you get `cublas64_12.dll is not found`, install
  them as in faster-whisper's README, or `import torch` (a CUDA 12 build) before faster_whisper, which loads them.

These are the exact settings behind every number on this page: greedy decoding (one candidate), no timestamps, no
previous text as context, no voice detection. On a CPU use `device="cpu", compute_type="int8"` (not timed by us).

**Long transcripts.** With ctranslate2 4.9.1, Whisper stops writing after half of `max_length` tokens.
faster-whisper's default `max_length` is 448, so it cuts a transcript after 224 tokens. Bangla needs about 5 tokens
per word with this tokenizer, so long clips lose their ending. `max_length = 880` allows 440 tokens, the same limit as
the original model. Values above 880 can run past Whisper's 448 positions and crash. Check this again if you use
another ctranslate2 version.

**Clip length.** We trained and scored on clips of 1–25 s. For long recordings, cut the audio at pauses first, for
example with `vad_filter=True` (we did not score this path).

## Results

Word error rate (WER, %): the share of reference words that are wrong, missing or added; lower is better. Greedy
decoding, one text normalizer for every system (`bangla_asr.common.text.normalize_bangla_text` in the repository).
Both models were scored on the same GPU type (A100). The change is this model minus the original, with a 95%
confidence interval from a paired bootstrap over recordings or speakers. An interval that includes 0 means no
measurable difference.

| Test set | Original | This model | Change [95% CI] |
|---|---:|---:|---:|
| DL Sprint 4.0 eval (media speech: drama, narration, news; 4,234 clips, 16.85 h) | 11.17 | 11.33 | +0.15 [−0.12, +0.49] |
| FLEURS test (read Wikipedia sentences, 920 clips) | 15.60 | 16.22 | +0.62 [+0.16, +1.18] |
| Common Voice test (read sentences, volunteers) | 10.14 | 10.16 | +0.02 [−0.06, +0.10] |
| Kathbath validation (read sentences) | 10.28 | 10.24 | −0.05 [−0.15, +0.07] |

The original scores 11.18 on DL Sprint eval on a T4 GPU and 11.17 on an A100. The table uses the A100 run.

**The FLEURS gap.** 266 of the 920 FLEURS transcripts differ from the original's, and the differences are spread over
the whole clip (no lost endings). faster-whisper computes its own audio features, and the standard pipeline adds
0.2 s of silence. We did not test which of the two causes the gap. 8-bit weights give the same result (within 0.03
points on every set), so it comes from the engine, not from the 8-bit numbers.

## Speed

RTX 3060 (12 GB), one clip at a time, 200 DL Sprint eval clips (48.8 min of audio), after 5 warm-up clips. "Time ÷
audio" is decoding time divided by audio length.

| Version | Time ÷ audio | 1 min of audio | GPU memory used | Size on disk |
|---|---:|---:|---:|---:|
| Original, Hugging Face Transformers, float16 | 0.248 | 14.9 s | +2,159 MB | 3.06 GB |
| **This model, float16** | **0.088** | **5.3 s** | +2,231 MB | 1.53 GB |
| This model, `compute_type="int8_float16"` | 0.108 | 6.5 s | +1,372 MB | 1.53 GB |

Decoding 8 clips at once makes the original faster too (time ÷ audio 0.052), so for large offline batches the gap is
smaller. One clip at a time is the case for live use.

## How it was made

```python
import ctranslate2
converter = ctranslate2.converters.TransformersConverter(
    "OmiKhan/bangla-asr-whisper-medium",
    copy_files=["tokenizer.json", "processor_config.json"])
converter.convert("bangla-asr-whisper-medium-ct2", quantization="float16")
```

ctranslate2 4.9.1, faster-whisper 1.2.1. The script is `pipeline/convert_ct2.py` in the repository. For training data,
training method and known weaknesses, see the [original model card](https://huggingface.co/OmiKhan/bangla-asr-whisper-medium).

## Limitations

Everything on the original model's card applies here. In short:
- Numbers: the model writes digits, and the value is right in only 56% (FLEURS) to 70% (DL Sprint) of cases.
- Dialects: regional dialect speech is much harder (above 50% WER on RegSpeech12).
- Spelling: the model follows the spelling of its training texts, which differ between corpora (ছিল / ছিলো).
- Scored on clips of 1–25 s, not on whole recordings.

## Citation

Mehboob Ehsan Khan, Nabigah Bin Sayeed, Nafisa Rodela. *Why N-best Rescoring Plateaus for Bangla Speech Recognition,
and How Far Fixing the Cause Goes.* CSE499 capstone, North South University, 2026.
[github.com/omikhan4901/asr](https://github.com/omikhan4901/asr)
