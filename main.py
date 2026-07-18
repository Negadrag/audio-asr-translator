import queue
import tkinter as tk
from tkinter import ttk

from asr_worker import (MODE_BOTH, MODE_TRANSCRIBE, MODE_TRANSLATE,
                        MODEL_SIZES, AsrWorker)
from audio_capture import list_output_devices
from transcript_panel import TranscriptPanel


class ControlPanel:
    def __init__(self, root):
        self.root = root
        root.title('Audio Translator')
        root.geometry('460x380')
        root.resizable(False, False)

        self.worker = None
        self.result_queue = queue.Queue()
        self.panel = None            # created lazily when first needed
        self.devices = []

        self._build_ui()
        self._load_devices()
        self._poll_queue()

    def _build_ui(self):
        pad = {'padx': 10, 'pady': 5}
        frame = ttk.Frame(self.root)
        frame.pack(fill='both', expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text='Listen to:').grid(row=0, column=0, sticky='w', **pad)
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(
            frame, textvariable=self.device_var, state='readonly', width=38)
        self.device_combo.grid(row=1, column=0, columnspan=2, sticky='we', **pad)

        ttk.Label(frame, text='Model:').grid(row=2, column=0, sticky='w', **pad)
        self.model_var = tk.StringVar(value='small (recommended)')
        ttk.Combobox(
            frame, textvariable=self.model_var, values=list(MODEL_SIZES.keys()),
            state='readonly', width=30,
        ).grid(row=2, column=1, sticky='we', **pad)

        ttk.Label(frame, text='Show:').grid(row=3, column=0, sticky='w', **pad)
        self.mode_var = tk.StringVar(value=MODE_TRANSLATE)
        ttk.Combobox(
            frame, textvariable=self.mode_var,
            values=[MODE_TRANSLATE, MODE_TRANSCRIBE, MODE_BOTH],
            state='readonly', width=30,
        ).grid(row=3, column=1, sticky='we', **pad)

        ttk.Label(frame, text='Pause before caption (s):').grid(row=4, column=0, sticky='w', **pad)
        self.pause_var = tk.DoubleVar(value=0.4)
        ttk.Spinbox(
            frame, from_=0.2, to=2.0, increment=0.1,
            textvariable=self.pause_var, width=8,
        ).grid(row=4, column=1, sticky='w', **pad)

        ttk.Label(frame, text='Max phrase length (s):').grid(row=5, column=0, sticky='w', **pad)
        self.segment_var = tk.DoubleVar(value=6.0)
        ttk.Spinbox(
            frame, from_=2.0, to=30.0, increment=1.0,
            textvariable=self.segment_var, width=8,
        ).grid(row=5, column=1, sticky='w', **pad)

        ttk.Label(frame, text='Input level:').grid(row=6, column=0, sticky='w', **pad)
        self.level = ttk.Progressbar(frame, maximum=1.0, length=200)
        self.level.grid(row=6, column=1, sticky='w', **pad)

        self.refresh_btn = ttk.Button(frame, text='Refresh devices', command=self._load_devices)
        self.refresh_btn.grid(row=7, column=0, sticky='we', **pad)

        self.toggle_btn = ttk.Button(frame, text='Start', command=self.on_toggle)
        self.toggle_btn.grid(row=7, column=1, sticky='we', **pad)

        self.status_var = tk.StringVar(value='Idle')
        ttk.Label(frame, textvariable=self.status_var, foreground='gray').grid(
            row=8, column=0, columnspan=2, sticky='w', **pad)

        note = ('Captures whatever is already playing on the selected output — '
                'no virtual cable needed, and you still hear it normally. '
                'Speech is translated to English as each phrase finishes; '
                'a shorter pause means faster captions but more fragments.')
        ttk.Label(frame, text=note, wraplength=420, foreground='#555').grid(
            row=9, column=0, columnspan=2, sticky='w', **pad)

        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    def _load_devices(self):
        try:
            self.devices = list_output_devices()
        except Exception as e:
            self.status_var.set(f'Error listing devices: {e}')
            return

        labels = [
            d['name'] + (' (default)' if d['is_default'] else '') for d in self.devices]
        self.device_combo.config(values=labels)
        if labels:
            self.device_var.set(labels[0])
            self.toggle_btn.config(state='normal')
        else:
            self.status_var.set('No capturable audio outputs found')
            self.toggle_btn.config(state='disabled')

    def on_toggle(self):
        if self.worker is None:
            self.start_worker()
        else:
            self.stop_worker()

    def start_worker(self):
        index = self.device_combo.current()
        if index < 0:
            return
        self.worker = AsrWorker(
            device_index=self.devices[index]['index'],
            model_label=self.model_var.get(),
            mode=self.mode_var.get(),
            max_segment=self.segment_var.get(),
            pause_gap=self.pause_var.get(),
            result_queue=self.result_queue,
        )
        self.worker.start()
        self._ensure_panel().show()
        self.toggle_btn.config(text='Stop')
        self.device_combo.config(state='disabled')
        self.refresh_btn.config(state='disabled')
        self.status_var.set('Starting...')

    def stop_worker(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.toggle_btn.config(text='Start')
        self.device_combo.config(state='readonly')
        self.refresh_btn.config(state='normal')
        self.status_var.set('Idle')
        self.level['value'] = 0

    def _ensure_panel(self):
        if self.panel is None:
            self.panel = TranscriptPanel(self.root, on_close=self._on_panel_closed)
        return self.panel

    def _on_panel_closed(self):
        # Closing the caption window is the natural way to say "stop".
        if self.worker is not None:
            self.stop_worker()

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.result_queue.get_nowait()
                if kind == 'status':
                    self.status_var.set(payload)
                elif kind == 'level':
                    self.level['value'] = payload
                elif kind == 'line':
                    self._ensure_panel().append(payload)
                elif kind == 'error':
                    self.status_var.set(f'Error: {payload}')
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    def on_close(self):
        self.stop_worker()
        if self.panel is not None:
            self.panel.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    ControlPanel(root)
    root.mainloop()


if __name__ == '__main__':
    main()
