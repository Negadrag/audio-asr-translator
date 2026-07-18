import queue
import threading
import time

import numpy as np

from audio_capture import TARGET_RATE, LoopbackRecorder
from cuda_setup import enable_cuda_libs

MODEL_SIZES = {
    'tiny (fastest, roughest)': 'tiny',
    'base': 'base',
    'small (recommended)': 'small',
    'medium (slower, better)': 'medium',
    'large-v3 (best, needs a strong GPU)': 'large-v3',
}

MODE_TRANSLATE = 'English translation'
MODE_TRANSCRIBE = 'Original language'
MODE_BOTH = 'Both (original + English)'

FRAME = 512                      # 32 ms — the window size Silero VAD expects
BATCH = 4                        # frames per VAD call (128 ms of lookahead)
WARMUP = 64                      # ~2 s of preceding audio replayed as context
SPEECH_PROB = 0.5                # Silero output above this counts as speech
MIN_SPEECH = 0.35                # ignore blips shorter than this
PRE_ROLL = 0.3                   # audio kept from just before speech started
TARGET_PEAK = 0.7                # utterances are normalised to this before ASR


class AsrWorker(threading.Thread):
    """Captures an audio output, splits it into utterances, and runs Whisper
    on each one as it completes.

    Results are pushed to a thread-safe queue as (kind, payload) tuples:
      - ('status', str)
      - ('error', str)
      - ('level', float)              current input loudness, 0.0-1.0
      - ('line', dict)                with:
            src   -> transcript in the original language ('' unless requested)
            text  -> English translation ('' in transcribe-only mode)
            lang  -> detected source language code
    """

    def __init__(self, device_index, model_label, mode, max_segment, pause_gap,
                 result_queue):
        super().__init__(daemon=True)
        self.device_index = device_index
        self.model_label = model_label
        self.mode = mode
        self.max_segment = max_segment
        self.pause_gap = pause_gap
        self.result_queue = result_queue
        self._stop_event = threading.Event()
        self._model = None
        self._vad = None
        self._last_line = None

    def stop(self):
        self._stop_event.set()

    def _load_model(self):
        """Load Whisper on the GPU if we can actually run on it, else CPU.

        The CUDA libraries are resolved lazily by CTranslate2, so constructing
        the model can succeed on a machine that then fails on the first encode.
        We do a throwaway inference here to find out now rather than mid-speech
        (it also pays the one-off kernel warmup cost, ~6 s, up front).
        """
        enable_cuda_libs()
        from faster_whisper import WhisperModel

        size = MODEL_SIZES[self.model_label]
        warmup = np.zeros(TARGET_RATE, dtype=np.float32)
        try:
            model = WhisperModel(size, device='cuda', compute_type='float16')
            list(model.transcribe(warmup, vad_filter=False)[0])
            return model, 'GPU (CUDA)'
        except Exception as e:
            self.result_queue.put(
                ('status', f'GPU unavailable ({type(e).__name__}), loading on CPU...'))
            model = WhisperModel(size, device='cpu', compute_type='int8')
            list(model.transcribe(warmup, vad_filter=False)[0])
            return model, 'CPU'

    def run(self):
        try:
            self.result_queue.put(
                ('status', f'Loading Whisper "{MODEL_SIZES[self.model_label]}" '
                           '(first run downloads the model)...'))
            self._model, device_label = self._load_model()
            # Silero decides where phrases end. An energy threshold can't: with
            # background music the level never drops, so nothing would ever
            # flush until the max-length cap forced it.
            from faster_whisper.vad import get_vad_model
            self._vad = get_vad_model()
        except Exception as e:
            self.result_queue.put(('error', f'Failed to load Whisper: {e}'))
            return

        recorder = LoopbackRecorder(self.device_index)
        try:
            recorder.start()
        except Exception as e:
            self.result_queue.put(('error', f'Could not capture that output: {e}'))
            return

        self.result_queue.put(('status', f'Listening — {device_label}'))
        try:
            self._listen(recorder)
        finally:
            recorder.stop()

    def _listen(self, recorder):
        buffer = np.zeros(0, dtype=np.float32)
        history = np.zeros(0, dtype=np.float32)
        pre_roll = []
        segment = []
        collecting = False
        silent_frames = 0
        frames_per_flush = max(1, int(self.pause_gap * TARGET_RATE / FRAME))
        pre_roll_frames = int(PRE_ROLL * TARGET_RATE / FRAME)
        max_frames = int(self.max_segment * TARGET_RATE / FRAME)
        block_size = FRAME * BATCH
        last_level = 0.0
        last_audio = time.time()

        def flush():
            nonlocal collecting, segment, silent_frames
            audio = np.concatenate(segment)
            collecting, segment, silent_frames = False, [], 0
            if len(audio) >= MIN_SPEECH * TARGET_RATE:
                self._handle_segment(audio)

        while not self._stop_event.is_set():
            try:
                buffer = np.concatenate([buffer, recorder.samples.get(timeout=0.2)])
            except queue.Empty:
                # WASAPI loopback delivers nothing at all while the output is
                # idle, so silence can arrive as an absence of frames rather
                # than as quiet ones. Without this, pausing a video mid-sentence
                # would leave the last phrase stuck waiting for a flush.
                if collecting and time.time() - last_audio > self.pause_gap:
                    flush()
                last_level *= 0.5
                self.result_queue.put(('level', min(1.0, last_level * 12)))
                continue

            last_audio = time.time()
            while len(buffer) >= block_size:
                block, buffer = buffer[:block_size], buffer[block_size:]
                probs = self._speech_probs(block, history)
                history = np.concatenate([history, block])[-FRAME * WARMUP:]

                rms = float(np.sqrt(np.mean(block * block)))
                # Smooth the meter so it decays visibly instead of flickering.
                last_level = max(rms, last_level * 0.8)

                for i, prob in enumerate(probs):
                    frame = block[i * FRAME:(i + 1) * FRAME]
                    if prob > SPEECH_PROB:
                        if not collecting:
                            collecting = True
                            segment = list(pre_roll)
                            pre_roll.clear()
                        segment.append(frame)
                        silent_frames = 0
                    elif collecting:
                        segment.append(frame)
                        silent_frames += 1
                    else:
                        pre_roll.append(frame)
                        if len(pre_roll) > pre_roll_frames:
                            pre_roll.pop(0)

                    if collecting and (silent_frames >= frames_per_flush
                                       or len(segment) >= max_frames):
                        flush()

            self.result_queue.put(('level', min(1.0, last_level * 12)))

    def _speech_probs(self, block, history):
        """Per-frame speech probability for one block of audio.

        Silero resets its recurrent state on every call, so each block is
        re-run with the preceding ~2 s prepended and those outputs discarded.
        Without that context it agrees with a whole-file analysis only ~74% of
        the time and chatters at block boundaries; with it, ~98%. Re-running
        the history is cheap next to Whisper (~80x realtime).
        """
        if len(history) == 0:
            return self._vad(block, num_samples=FRAME).reshape(-1)
        probs = self._vad(np.concatenate([history, block]), num_samples=FRAME)
        return probs.reshape(-1)[len(history) // FRAME:]

    def _handle_segment(self, audio):
        started = time.time()
        try:
            src, text, lang = self._recognize(audio)
        except Exception as e:
            self.result_queue.put(('error', str(e)))
            return

        if not (src or text):
            return
        line = {'src': src, 'text': text, 'lang': lang}
        # Whisper can loop on music or room tone; drop verbatim repeats.
        if (src, text) == self._last_line:
            return
        self._last_line = (src, text)

        self.result_queue.put(('line', line))
        self.result_queue.put((
            'status',
            f'Listening — {len(audio) / TARGET_RATE:.1f}s clip in '
            f'{time.time() - started:.1f}s'))

    def _recognize(self, audio):
        audio = self._normalize(audio)
        src = text = ''
        lang = ''
        if self.mode in (MODE_TRANSCRIBE, MODE_BOTH):
            src, lang = self._run(audio, 'transcribe')
        if self.mode in (MODE_TRANSLATE, MODE_BOTH):
            text, lang = self._run(audio, 'translate')
        return src, text, lang

    @staticmethod
    def _normalize(audio):
        """Bring the clip up to a consistent level for Whisper.

        Output devices vary wildly in how loud they run, and downmixing a
        multichannel device (7.1 speakers) to mono divides the level by the
        number of channels even when only the front pair carries sound.
        """
        peak = float(np.abs(audio).max())
        if peak < 1e-6:
            return audio
        return audio * min(TARGET_PEAK / peak, 30.0)

    def _run(self, audio, task):
        # vad_filter drops non-speech inside the clip, which is the main defence
        # against Whisper hallucinating phrases over music or silence.
        # condition_on_previous_text=False keeps each utterance independent —
        # with streaming chunks it otherwise drifts into repetition loops.
        segments, info = self._model.transcribe(
            audio,
            task=task,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = ' '.join(s.text.strip() for s in segments).strip()
        return text, getattr(info, 'language', '') or ''
