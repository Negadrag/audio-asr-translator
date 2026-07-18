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
- **Works over background music** — phrase splitting uses the Silero neural voice
  detector, which tells speech from music. A plain loudness threshold cannot, and stalls
  captions badly on anything with a soundtrack.
- **GPU aware** — uses CUDA if it's usable, otherwise falls back to CPU automatically.

## Requirements

- Windows (WASAPI loopback capture is Windows-only)
- Python 3.9+ (developed on 3.14, Windows 11)
- No internet connection needed, except for the one-time model download

## Installation

```bash
git clone https://github.com/Negadrag/audio-asr-translator.git
cd audio-asr-translator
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
4. **Pause before caption** — how much silence ends a phrase (default 0.4 s). This is the
   main latency control: lower is faster but chops sentences into fragments, which also
   costs some translation quality since Whisper has less context to work with.
5. **Max phrase length** — the cap for speech with no pause at all. Only reached when
   someone talks continuously; it's a backstop, not the normal path.
6. Click **Start**. The caption window opens and fills in as people speak.

The **input level** meter shows what the app is hearing. If it stays flat while audio is
playing, you've selected the wrong output.

### If captions lag behind the audio

Latency per phrase is roughly *pause gap + inference time*, so:

- **Lower "Pause before caption"** to 0.3 s or 0.2 s. Biggest single lever.
- **Check the status line.** It reports each clip as `N.Ns clip in M.Ms`. If `N` is
  consistently equal to your max phrase length, phrases aren't being detected as ending —
  see below. If `M` is large, the model is the bottleneck: drop a size or enable GPU.
- **Use the GPU.** On CPU, `medium` and `large-v3` cannot keep up with real time, and lag
  accumulates without bound rather than settling.
- **"Both" mode runs Whisper twice per phrase.** Switch to English-only if you don't need
  the original text.

If every clip comes back at exactly the max phrase length, the voice detector isn't
finding pauses. That was the behaviour of the original energy-threshold splitter on audio
with background music — it is now handled by Silero, but very loud or heavily compressed
audio can still mask short pauses. Raising the pause gap slightly can paradoxically help
there, by waiting for a real gap instead of cutting at the cap.

### Tips

- Closing the caption window stops capture; reopening happens on the next **Start**.
- The caption window is always-on-top by default so it can sit over a fullscreen-windowed
  video. Untick it if you'd rather it behave like a normal window.
- Nothing is captured while the selected output is completely idle — Windows delivers no
  loopback audio at all in that state. This is normal and costs nothing.

## How it works

1. `audio_capture.py` opens a WASAPI loopback stream on the chosen output, downmixes to
   mono, and resamples to the 16 kHz Whisper expects.
2. `asr_worker.py` runs Silero VAD over 32 ms frames, buffering speech and flushing a
   phrase once the configured gap of non-speech follows it (or the max length is hit).
   Silero resets its recurrent state per call, so each block is re-run with ~2 s of
   preceding audio as context — without that it agrees with a whole-file analysis only
   ~74% of the time. Each phrase is normalised and handed to Whisper with
   `task="translate"`, which emits English directly.
3. `transcript_panel.py` appends each result to the caption window; `main.py` ties the
   controls, the worker thread, and the window together over a queue.

## Known limitations

- Windows only, because it relies on WASAPI loopback.
- Whisper translates *to* English only. That's a model limitation, not an app one.
- Music and noisy audio can produce spurious phrases. Silero gates phrase detection and
  Whisper's own VAD filter runs inside each call, but sung vocals in particular will
  still be picked up and translated.
- Captions are phrase-by-phrase, not word-by-word — a phrase appears once its sentence
  has finished, not as it's being spoken.

## License

MIT — see [LICENSE](LICENSE).
