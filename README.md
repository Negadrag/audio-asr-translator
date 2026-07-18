# Audio Translator

A desktop tool that listens to whatever is playing on one of your computer's audio
outputs, and shows a running English translation in a live caption window. Useful for
foreign-language videos, streams, calls, games, or anything else your speakers are
playing that you don't understand.

Built with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (offline speech
recognition **and** translation) and WASAPI loopback capture, so no audio is uploaded
anywhere and no virtual audio cable is needed.

Companion project to [Screen OCR Translator](https://github.com/Negadrag/screen-ocr-translator),
which does the same thing for on-screen text.

## Features

- **Listens to your speakers, not your microphone** — WASAPI loopback taps the audio a
  device is already playing. You keep hearing it normally; nothing is rewired.
- **Pick any output** — speakers, headphones, or a monitor's HDMI audio.
- **Fully offline translation** — Whisper translates ~100 languages straight to English
  in a single pass. No translation API, no network calls, no per-request latency.
- **Auto-detected source language** — no need to say what you're listening to.
- **Live caption window** — always-on-top by default, auto-scrolling, selectable text.
- **Three display modes** — English translation, the original language, or both.
- **Phrase-level streaming** — audio is split on natural pauses, so a caption appears
  roughly a second after each sentence finishes rather than at the end of a recording.
- **GPU aware** — uses CUDA if it's usable, otherwise falls back to CPU automatically.

## Requirements

- Windows (WASAPI loopback capture is Windows-only)
- Python 3.9+ (developed on 3.14, Windows 11)
- No internet connection needed, except for the one-time model download

## Installation

```bash
git clone https://github.com/Negadrag/audio-translator.git
cd audio-translator
pip install -r requirements.txt
```

The first run downloads the Whisper model weights (~500 MB for `small`), which are then
cached in `~/.cache/huggingface`.

### GPU acceleration (NVIDIA / CUDA)

Whisper runs on the CPU out of the box — usable with `tiny`/`base`, but slow on the
larger models. With an NVIDIA GPU it is dramatically faster (`small` processes an 8-second
clip in ~0.3 s on an RTX 5080), which is what makes the bigger, more accurate models
practical in real time.

```bash
pip install -r requirements-gpu.txt
```

> **Important:** CTranslate2, the engine behind faster-whisper, links against the **CUDA 12**
> runtime. If you already have PyTorch installed with a CUDA 13 build, it does *not*
> satisfy this — it ships `cublas64_13.dll` where CTranslate2 looks for `cublas64_12.dll`.
> The `requirements-gpu.txt` wheels install the right versions side by side, and
> `cuda_setup.py` puts them on the DLL search path at startup. The two coexist fine.

When you click **Start**, the status line shows which device is in use
(e.g. `Listening — GPU (CUDA)`). If the GPU can't be used, it says so and drops to CPU
rather than failing.

## Usage

```bash
python main.py
```

1. **Listen to** — pick the output you want to capture. Your default output is listed
   first; if the audio is playing through headphones or a monitor, pick that instead.
2. **Model** — `small` is a good balance. Move up to `medium`/`large-v3` for better
   accuracy on hard audio if you have a GPU; drop to `tiny`/`base` on CPU.
3. **Show** — English translation (default), the original language, or both. "Both" runs
   Whisper twice per phrase, so it costs roughly double.
4. **Max phrase length** — the longest stretch of continuous speech captioned as one
   unit. Lower it if speech is uninterrupted and captions feel delayed; raise it to keep
   long sentences whole.
5. Click **Start**. The caption window opens and fills in as people speak.

The **input level** meter shows what the app is hearing. If it stays flat while audio is
playing, you've selected the wrong output.

### Tips

- Closing the caption window stops capture; reopening happens on the next **Start**.
- The caption window is always-on-top by default so it can sit over a fullscreen-windowed
  video. Untick it if you'd rather it behave like a normal window.
- Nothing is captured while the selected output is completely idle — Windows delivers no
  loopback audio at all in that state. This is normal and costs nothing.

## How it works

1. `audio_capture.py` opens a WASAPI loopback stream on the chosen output, downmixes to
   mono, and resamples to the 16 kHz Whisper expects.
2. `asr_worker.py` runs a small energy-based voice detector over 30 ms frames, buffering
   speech and flushing a phrase once ~0.6 s of silence follows it (or the max length is
   hit). Each phrase is normalised and handed to Whisper with `task="translate"`, which
   emits English directly.
3. `transcript_panel.py` appends each result to the caption window; `main.py` ties the
   controls, the worker thread, and the window together over a queue.

## Known limitations

- Windows only, because it relies on WASAPI loopback.
- Whisper translates *to* English only. That's a model limitation, not an app one.
- Music and noisy audio can produce spurious phrases. Whisper's built-in VAD filter is
  enabled to suppress most of this, and verbatim repeats are dropped.
- Captions are phrase-by-phrase, not word-by-word — a phrase appears once its sentence
  has finished, not as it's being spoken.

## License

MIT — see [LICENSE](LICENSE).
