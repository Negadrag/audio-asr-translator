import queue
from math import gcd

import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly

# Whisper always works at 16 kHz mono, so we resample once at capture time.
TARGET_RATE = 16000
CHUNK_SECONDS = 0.05


def list_output_devices():
    """Return the audio outputs that can be captured via WASAPI loopback.

    Each entry is a dict with 'index', 'name', 'rate', 'channels' and
    'is_default'. Loopback taps whatever Windows is already playing to that
    device, so nothing needs to be rewired and no virtual cable is required.
    """
    audio = pyaudio.PyAudio()
    try:
        try:
            wasapi = audio.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_name = audio.get_device_info_by_index(
                wasapi['defaultOutputDevice'])['name']
        except Exception:
            default_name = None

        devices = []
        for info in audio.get_loopback_device_info_generator():
            # Loopback devices are named "<output name> [Loopback]".
            name = info['name'].replace(' [Loopback]', '')
            devices.append({
                'index': info['index'],
                'name': name,
                'rate': int(info['defaultSampleRate']),
                'channels': int(info['maxInputChannels']),
                'is_default': default_name is not None and name == default_name,
            })
    finally:
        audio.terminate()

    devices.sort(key=lambda d: not d['is_default'])
    return devices


class LoopbackRecorder:
    """Captures everything playing on one audio output and exposes it as
    16 kHz mono float32 chunks on a queue.

    Downmixing and resampling happen in the PortAudio callback (both are cheap
    for 50 ms of audio), so consumers only ever see Whisper-ready samples.
    """

    def __init__(self, device_index):
        self.device_index = device_index
        self.samples = queue.Queue()
        self._audio = None
        self._stream = None
        self._channels = 1
        self._rate = TARGET_RATE
        self._up = self._down = 1

    def start(self):
        self._audio = pyaudio.PyAudio()
        info = self._audio.get_device_info_by_index(self.device_index)
        self._channels = int(info['maxInputChannels'])
        self._rate = int(info['defaultSampleRate'])
        # Reduce the resampling ratio once, not on every callback
        # (48 kHz -> 3:1, 44.1 kHz -> 441:160).
        divisor = gcd(self._rate, TARGET_RATE)
        self._up, self._down = TARGET_RATE // divisor, self._rate // divisor

        self._stream = self._audio.open(
            format=pyaudio.paInt16,
            channels=self._channels,
            rate=self._rate,
            input=True,
            input_device_index=self.device_index,
            frames_per_buffer=int(self._rate * CHUNK_SECONDS),
            stream_callback=self._on_audio,
        )
        self._stream.start_stream()

    def _on_audio(self, in_data, frame_count, time_info, status):
        mono = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
        if self._channels > 1:
            mono = mono.reshape(-1, self._channels).mean(axis=1)
        self.samples.put(self._to_target_rate(mono))
        return (None, pyaudio.paContinue)

    def _to_target_rate(self, mono):
        if self._rate == TARGET_RATE:
            return mono
        # resample_poly low-pass filters as it decimates, so we don't alias
        # high frequencies down into the speech band.
        return resample_poly(mono, self._up, self._down)

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._audio is not None:
            self._audio.terminate()
            self._audio = None
