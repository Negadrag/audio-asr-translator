import time
import tkinter as tk
from collections import deque
from tkinter import ttk
from tkinter import scrolledtext

MAX_LINES = 500


class TranscriptPanel:
    """The live caption window: an ordinary resizable window that appends each
    utterance as it is recognised, newest at the bottom.

    Text stays selectable so it can be copied out, and the window can be pinned
    on top of whatever you're watching.
    """

    def __init__(self, root, on_close=None):
        self.root = root
        self.on_close = on_close
        self._starts = deque()   # a Tk mark at the first line of each entry
        self._seq = 0

        self.window = tk.Toplevel(root)
        self.window.title('Live Translation')
        self.window.geometry('560x420')
        self.window.minsize(320, 180)
        self.window.configure(bg='#1e1e1e')

        bar = tk.Frame(self.window, bg='#1e1e1e')
        bar.pack(fill='x', padx=8, pady=(6, 0))

        self.topmost_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            bar, text='Always on top', variable=self.topmost_var,
            command=self._apply_topmost).pack(side='left')

        self.autoscroll_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            bar, text='Auto-scroll', variable=self.autoscroll_var).pack(side='left', padx=8)

        ttk.Button(bar, text='Clear', command=self.clear).pack(side='right')

        self.text = scrolledtext.ScrolledText(
            self.window, wrap='word', state='disabled',
            bg='#1e1e1e', fg='#e8e8e8', borderwidth=0,
            padx=12, pady=12, font=('Segoe UI', 12),
        )
        self.text.pack(fill='both', expand=True)
        self.text.tag_configure('meta', foreground='#6f6f6f', font=('Segoe UI', 9))
        self.text.tag_configure('src', foreground='#8a8a8a', font=('Segoe UI', 10))
        self.text.tag_configure(
            'tr', foreground='#00ff88', font=('Segoe UI', 14, 'bold'), spacing3=10)

        self._apply_topmost()
        self.window.protocol('WM_DELETE_WINDOW', self._handle_close)

    def _apply_topmost(self):
        self.window.attributes('-topmost', self.topmost_var.get())

    def _handle_close(self):
        self.window.withdraw()
        if self.on_close:
            self.on_close()

    def append(self, line):
        """Add one recognised utterance. `line` is the dict from AsrWorker."""
        src, text, lang = line.get('src', ''), line.get('text', ''), line.get('lang', '')

        self.text.configure(state='normal')

        # Mark where this entry starts. Entries are 2 or 3 lines depending on
        # mode, so trimming by line count would eventually cut one in half;
        # marks move with the text and always point at a real entry boundary.
        self._seq += 1
        mark = f'entry{self._seq}'
        self.text.mark_set(mark, 'end-1c')
        self.text.mark_gravity(mark, 'left')
        self._starts.append(mark)

        stamp = time.strftime('%H:%M:%S')
        self.text.insert('end', f'{stamp}  {lang}\n' if lang else f'{stamp}\n', 'meta')
        if src:
            self.text.insert('end', src + '\n', 'src')
        if text:
            self.text.insert('end', text + '\n', 'tr')

        if len(self._starts) > MAX_LINES:
            dropped = self._starts.popleft()
            self.text.delete('1.0', self._starts[0])
            self.text.mark_unset(dropped)
        self.text.configure(state='disabled')

        if self.autoscroll_var.get():
            self.text.see('end')

    def clear(self):
        self.text.configure(state='normal')
        self.text.delete('1.0', 'end')
        self.text.configure(state='disabled')
        for mark in self._starts:
            self.text.mark_unset(mark)
        self._starts.clear()

    def show(self):
        self.window.deiconify()
        self.window.lift()

    def close(self):
        self.window.destroy()
