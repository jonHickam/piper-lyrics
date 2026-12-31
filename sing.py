#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 jonHickam
"""Speak or "sing" lyrics live with a Piper voice. See README.md for keys and setup."""
from __future__ import annotations

import argparse
import logging
import os
import queue
import shutil
import signal
import sys
import textwrap
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPEAT_GUARD = 0.6  # seconds; ignores bounce and a held-down space bar


# ---------------------------------------------------------------- sound shaping

def trim_silence(x, sr):
    """Drop near-silence at both ends: at the start it would be felt as delay."""
    if not len(x):
        return x
    loud = np.flatnonzero(np.abs(x) > 0.02 * np.max(np.abs(x)))
    if not len(loud):
        return x[:0]
    return x[max(0, loud[0] - sr // 200): loud[-1] + sr // 50]


def vowel_mask(x, sr):
    """Per 10 ms hop: True where the sound is loud and pitched, so it can be held."""
    hop, win = sr // 100, sr // 25
    lo, hi = sr // 400, sr // 70  # pitch periods for 400 Hz down to 70 Hz
    count = len(x) // hop
    padded = np.concatenate([np.zeros(win // 2), x, np.zeros(win + hi)])
    rms, pitched = np.zeros(count), np.zeros(count)
    for i in range(count):
        seg = padded[i * hop: i * hop + win + hi]
        a = seg[:win]
        energy = np.concatenate([[0.0], np.cumsum(seg * seg)])
        rms[i] = np.sqrt(energy[win] / win)
        lags = np.correlate(seg, a, "valid")[lo:hi]
        other = (energy[win:] - energy[:-win])[lo:hi]
        pitched[i] = np.max(lags / np.sqrt(energy[win] * other + 1e-9))
    if not count:
        return np.zeros(0, bool)
    mask = (pitched > 0.7) & (rms > 0.3 * np.percentile(rms, 95))
    # Leave the edges of each vowel alone, so attacks and consonants stay crisp.
    inner = mask.copy()
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    return inner


def hold_vowels(x, sr, hold):
    """Make vowels `hold` times longer at the same pitch; copy the rest unchanged."""
    win, search = sr // 25, sr // 100
    step = win // 2
    if hold <= 1 or len(x) < 2 * win:
        return x
    hop = sr // 100
    mask = vowel_mask(x, sr)
    lengths = np.where(mask, hold, 1.0) * hop
    out_edges = np.concatenate([[0.0], np.cumsum(lengths)])
    in_edges = np.arange(len(mask) + 1) * hop
    total = int(out_edges[-1])
    fade = np.hanning(win + 1)[:win]
    src = np.concatenate([x, np.zeros(2 * win + search)])
    out = np.zeros(total + 2 * win)
    out[:step] = src[:step] * (1 - fade[:step])
    pos = 0
    for start in range(0, total, step):
        if start:
            # Of the places near where we should be, pick the one that best
            # continues the wave already playing, so there is no click.
            target = int(np.interp(start, out_edges, in_edges))
            follow = src[pos + step: pos + step + win]
            first = max(0, target - search)
            area = src[first: target + search + win]
            score = np.correlate(area, follow, "valid")
            energy = np.concatenate([[0.0], np.cumsum(area * area)])
            score = score / np.sqrt(energy[win:] - energy[:-win] + 1e-6)
            pos = min(first + int(np.argmax(score)), len(x))
        out[start: start + win] += src[pos: pos + win] * fade
    return out[:total].astype(np.float32)


def band(x, sr, low, high):
    """Keep roughly low..high Hz, with gentle slopes."""
    freq = np.fft.rfftfreq(len(x), 1 / sr) + 1e-6
    shape = 1 / np.sqrt((1 + (low / freq) ** 4) * (1 + (freq / high) ** 4))
    return np.fft.irfft(np.fft.rfft(x) * shape, len(x))


def scream(x, sr, amount):
    """Roughen a voice: growl, overdrive and rasp. The pitch stays, for the corrector."""
    if amount <= 0 or len(x) < sr // 20:
        return x
    size = len(x)
    peak = float(np.max(np.abs(x)))
    loudness = float(np.sqrt(np.mean(x * x)))
    if peak < 1e-4:
        return x
    noise = np.random.default_rng(1).standard_normal((2, size))  # same result every time
    envelope = np.maximum(band(np.abs(x), sr, 0, 25), 0)
    # Growl: uneven flutter in loudness, as in a rough throat.
    flutter = band(noise[0], sr, 25, 80)
    growl = 1 + 0.8 * amount * np.tanh(flutter / np.std(flutter))
    # Rasp: hiss that follows the voice, so the gaps stay quiet.
    rasp = band(noise[1], sr, 1200, 5000)
    rasp *= 0.7 * amount * envelope / np.std(rasp)
    voice = band(x, sr, 150, sr) + amount * band(x, sr, 1500, 4500)
    # Overdrive at 4 times the sample rate, which avoids false extra tones.
    spectrum = np.fft.rfft(voice * growl + rasp)
    wide = np.fft.irfft(spectrum, size * 4) * 4
    drive = (1 + 14 * amount) / peak
    wide = np.tanh(drive * wide + 0.25 * amount) - np.tanh(0.25 * amount)
    out = np.fft.irfft(np.fft.rfft(wide)[:size // 2 + 1], size) / 4
    out = band(out, sr, 120, 6500)
    # A bit louder than the clean voice (3 dB at most), and never above its peak.
    gain = min(1.41 * loudness / np.sqrt(np.mean(out * out)), peak / np.max(np.abs(out)))
    return (out * gain).astype(np.float32)


def make_loop(audio, end, rate, seconds):
    """A loop of the sound just before `end`, or None if there is too little of it."""
    end = min(end, len(audio))
    join, search = rate // 100, rate // 100
    start = max(join, end - int(rate * seconds))
    if end - start < 2 * join:
        return None
    # Shift the start by up to 10 ms so the wave lines up where the loop repeats.
    tail = audio[end - join: end]
    first = max(join, start - search)
    last = max(first, min(start + search, end - 2 * join))
    area = audio[first - join: last]
    energy = np.concatenate([[0.0], np.cumsum(area * area)])
    score = np.correlate(area, tail, "valid") / np.sqrt(energy[join:] - energy[:-join] + 1e-6)
    start = first + int(np.argmax(score))
    loop = audio[start: end].copy()
    ramp = np.linspace(0, 1, join, dtype=np.float32)
    loop[-join:] = tail * (1 - ramp) + audio[start - join: start] * ramp
    return loop


# ---------------------------------------------------------------- voice

class Singer:
    def __init__(self, model, hold, slow, volume, scream_amount=0.6, scream_all=False):
        from piper_tts import PiperVoice, SynthesisConfig

        self.voice = PiperVoice.load(model)
        self.rate = self.voice.config.sample_rate
        self.hold = hold
        self.scream_amount = scream_amount
        self.scream_all = scream_all
        self.config = SynthesisConfig(
            length_scale=self.voice.config.length_scale * slow, volume=volume)
        self.render("ready")  # the first sentence is slow, so get it over with now

    def render(self, text):
        gap = np.zeros(self.rate // 5, np.float32)
        parts = []
        amount = self.scream_amount if self.scream_all or text.startswith("!") else 0
        text = text.lstrip("! ")
        for chunk in self.voice.synthesize(text, self.config):
            if parts:
                parts.append(gap)
            sound = trim_silence(chunk.audio_float_array, self.rate)
            sound = hold_vowels(sound, self.rate, self.hold)
            parts.append(scream(sound, self.rate, amount))
        return np.concatenate(parts).astype(np.float32) if parts else gap[:0]


class Renderer(threading.Thread):
    """Prepares sound in the background: typed text first, then the lines ahead."""

    def __init__(self, singer, lines, notify):
        super().__init__(daemon=True)
        self.singer, self.lines, self.notify = singer, lines, notify
        self.ready = {}   # line index, or ("typed", n) -> audio
        self.typed = []   # [(key, text)]
        self.next = 0
        self.wake = threading.Condition()

    def aim(self, index):
        with self.wake:
            self.next = index
            self.wake.notify()

    def say(self, key, text):
        with self.wake:
            self.typed.append((key, text))
            self.wake.notify()

    def _job(self):
        if self.typed:
            return self.typed.pop(0)
        count = len(self.lines)
        for i in list(range(self.next, count)) + list(range(min(self.next, count))):
            if i not in self.ready:
                return i, self.lines[i][1]
        return None

    def run(self):
        while True:
            with self.wake:
                job = self._job()
                while job is None:
                    self.wake.wait()
                    job = self._job()
            key, text = job
            error = ""
            try:
                audio = self.singer.render(text)
            except Exception as exc:  # one bad line must not end the show
                audio, error = np.zeros(0, np.float32), f"Could not speak that: {exc}"
            self.ready[key] = audio
            self.notify("ready", key, error)


# ---------------------------------------------------------------- sound output

class Player:
    """One output stream that stays open, so a key press only swaps the sound in."""

    def __init__(self, rate, device, latency, notify):
        import sounddevice as sd

        self.notify = notify
        self.current = None   # [audio, position, key time or None]
        self.fading = None    # what was cut off, faded out over 10 ms
        self.last = None      # the most recent sound, which a latch can grab
        self.loop = None      # [audio, position] while latched
        self.loop_fading = None
        self.paused = None    # the rest of a line that was latched part way
        self.dropouts = 0
        self.rate = self.voice_rate = rate
        extra = None
        if sys.platform == "win32":
            if device is None:
                for api in sd.query_hostapis():
                    if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                        device = api["default_output_device"]
            if device is not None:
                api = sd.query_devices(device, "output")["hostapi"]
                if "WASAPI" in sd.query_hostapis(api)["name"]:
                    extra = sd.WasapiSettings(auto_convert=True)
        options = dict(device=device, channels=1, dtype="float32", extra_settings=extra)
        try:
            sd.check_output_settings(samplerate=rate, **options)
        except sd.PortAudioError:  # device insists on its own rate
            self.rate = int(sd.query_devices(device, "output")["default_samplerate"])
        self.stream = sd.OutputStream(samplerate=self.rate, latency=latency,
                                      callback=self._callback, **options)
        self.stream.start()
        self.device_name = sd.query_devices(self.stream.device)["name"]

    def fit(self, audio):
        if self.rate == self.voice_rate or not len(audio):
            return audio
        count = int(len(audio) * self.rate / self.voice_rate)
        where = np.arange(count) * self.voice_rate / self.rate
        return np.interp(where, np.arange(len(audio)), audio).astype(np.float32)

    def play(self, audio, pressed):
        self.paused = None
        self.last = item = [self.fit(audio), 0, pressed]
        self.fading, self.current = self.current, item

    def stop(self):
        self.paused = None
        self.fading, self.current = self.current, None

    def latch(self, seconds):
        """Hold the sound that just played. A line in progress waits meanwhile."""
        if self.loop:
            return True
        playing = self.current
        source = playing or self.last
        loop = make_loop(source[0], source[1], self.rate, seconds) if source else None
        if loop is None:
            return False
        if playing:
            self.paused = playing
            self.fading, self.current = playing, None
        self.loop = [loop, 0]
        return True

    def release(self):
        """End the held sound and carry on with a line that was waiting."""
        self.loop_fading, self.loop = self.loop, None
        paused, self.paused = self.paused, None
        if paused and paused[1] < len(paused[0]):
            self.last = item = [paused[0], paused[1], None]
            self.current = item

    @property
    def busy(self):
        return self.current is not None

    def _callback(self, out, frames, when, status):
        if status.output_underflow:
            self.dropouts += 1
        out.fill(0)
        size = min(frames, self.rate // 100)
        up = np.linspace(0, 1, size, dtype=np.float32)
        fading, self.fading = self.fading, None
        if fading:
            tail = fading[0][fading[1]: fading[1] + size]
            out[:len(tail), 0] = tail * up[::-1][:len(tail)]
        for held, ending in ((self.loop, False), (self.loop_fading, True)):
            if held:
                loop, at = held
                part = np.take(loop, np.arange(at, at + frames), mode="wrap")
                if ending:
                    part[:size] *= up[::-1]
                    part[size:] = 0
                    self.loop_fading = None
                elif at == 0:
                    part[:size] *= up
                held[1] = at + frames
                out[:, 0] += part
        now = self.current
        if now is not None:
            self._line(now, out, frames, up, when)
        # A line sung over a held sound can be too loud together: round it off.
        over = np.abs(out) > 0.95
        if over.any():
            out[over] = np.sign(out[over]) * (
                0.95 + 0.05 * np.tanh((np.abs(out[over]) - 0.95) / 0.05))

    def _line(self, now, out, frames, up, when):
        audio, at, pressed = now
        part = audio[at: at + frames]
        if pressed is None:  # carrying on after a latch
            part = part.copy()
            part[:len(up)] *= up[:len(part)]
            now[2] = 0
        out[:len(part), 0] += part
        now[1] = at + frames
        if at == 0 and pressed:
            ahead = when.outputBufferDacTime - when.currentTime
            if not 0 < ahead < 2:
                ahead = self.stream.latency
            self.notify("sound", (time.perf_counter() - pressed + ahead) * 1000, "")
        if now[1] >= len(audio) and self.current is now:
            self.current = None
            self.notify("done", None, "")


# ---------------------------------------------------------------- keyboard

class Keyboard(threading.Thread):
    """Sends ("key", name, time) events, blocking on the console so nothing is polled."""

    WINDOWS = {"H": "up", "P": "down", "G": "home"}
    UNIX = {"[A": "up", "[B": "down", "[H": "home", "OA": "up", "OB": "down",
            "OH": "home", "[1~": "home"}
    PLAIN = {" ": "space", "\t": "tab", "\r": "enter", "\n": "enter", "\x1b": "esc",
             "\x08": "backspace", "\x7f": "backspace", "\x03": "quit",
             "\x0c": "latch", "\x12": "release"}

    def __init__(self, events):
        super().__init__(daemon=True)
        self.events = events
        self.saved = None
        if os.name != "nt":
            import termios
            import tty
            self.saved = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)

    def restore(self):
        if self.saved:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.saved)

    def run(self):
        read = self._windows if os.name == "nt" else self._unix
        while True:
            name = read()
            if name:
                self.events.put(("key", name, time.perf_counter()))

    def _windows(self):
        import msvcrt
        ch = msvcrt.getwch()
        if ch in "\x00\xe0":
            return self.WINDOWS.get(msvcrt.getwch())
        return self.PLAIN.get(ch, ch if ch.isprintable() else None)

    def _unix(self):
        import select
        fd = sys.stdin.fileno()
        raw = os.read(fd, 1)
        if not raw:  # terminal closed
            time.sleep(0.1)
            return None
        if raw == b"\x1b" and select.select([fd], [], [], 0.03)[0]:
            return self.UNIX.get(os.read(fd, 8).decode("ascii", "ignore"))
        while raw[0] >= 0xC0 and len(raw) < (2 if raw[0] < 0xE0 else 3 if raw[0] < 0xF0 else 4):
            raw += os.read(fd, 1)
        ch = raw.decode("utf-8", "ignore")
        return self.PLAIN.get(ch, ch if ch.isprintable() and ch else None)


# ---------------------------------------------------------------- the show

class Show:
    def __init__(self, lines, singer, args):
        self.lines = lines          # [(line number in file, text, starts a verse)]
        self.events = queue.Queue()
        self.renderer = Renderer(singer, lines, self._notify)
        self.player = Player(singer.rate, args.device, args.latency, self._notify)
        self.latch_seconds = args.latch / 1000
        self.typing = not lines
        self.draft = ""
        self.next = 0
        self.now = ""
        self.message = ""
        self.delay = None
        self.waiting = None         # (key, time pressed) not prepared in time
        self.typed_count = 0
        self.last_space = self.last_quit = -10.0

    def _notify(self, kind, value, extra):
        self.events.put((kind, value, extra))

    def run(self):
        signal.signal(signal.SIGINT, lambda *_: self.events.put(
            ("key", "quit", time.perf_counter())))
        keyboard = Keyboard(self.events)
        self.renderer.start()
        keyboard.start()
        sys.stdout.write("\x1b[?1049h\x1b[?25l")
        try:
            self.draw()
            while True:
                try:
                    kind, value, extra = self.events.get(timeout=1)
                except queue.Empty:  # lets Windows deliver Ctrl+C
                    continue
                if kind == "key":
                    if self.on_key(value, extra) == "quit":
                        return
                elif kind == "ready":
                    if extra:
                        self.message = extra
                    if self.waiting and self.waiting[0] == value:
                        self.start(value, self.waiting[1])
                elif kind == "sound":
                    self.delay = value
                if self.events.empty():
                    self.draw()
        finally:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
            keyboard.restore()

    def start(self, key, pressed):
        audio = self.renderer.ready.get(key)
        if audio is None:
            self.waiting = (key, pressed)
            self.message = "Preparing that line, it will play as soon as it is ready"
            return
        self.waiting = None
        self.message = ""
        if isinstance(key, tuple):
            del self.renderer.ready[key]
        if len(audio):
            self.player.play(audio, pressed)
        else:
            self.player.stop()
            self.message = "Nothing to speak in that line"

    def on_key(self, key, pressed):
        if key == "quit":
            if pressed - self.last_quit < 2:
                return "quit"
            self.last_quit = pressed
            self.message = "Press Ctrl+C again to quit"
        elif key == "tab":
            if self.lines:
                self.typing = not self.typing
        elif key == "latch" or (key in "lL" and not self.typing):
            if self.player.latch(self.latch_seconds):
                self.message = ""
            else:
                self.message = "Nothing has played yet, so there is nothing to latch"
        elif key == "release" or (key in "rR" and not self.typing):
            self.player.release()
        elif key == "esc":
            self.waiting = None
            self.player.stop()
            self.player.release()
            self.message = "Stopped"
        elif self.typing:
            self.type_key(key, pressed)
        else:
            self.file_key(key, pressed)

    def type_key(self, key, pressed):
        if key == "enter":
            text, self.draft = self.draft.strip(), ""
            if text:
                self.typed_count += 1
                self.now = text
                job = ("typed", self.typed_count)
                self.renderer.say(job, text)
                self.start(job, pressed)
        elif key == "backspace":
            self.draft = self.draft[:-1]
        elif key == "space":
            self.draft += " "
        elif len(key) == 1:
            self.draft += key

    def file_key(self, key, pressed):
        if key == "space":
            held = pressed - self.last_space < REPEAT_GUARD
            self.last_space = pressed
            if held:
                return
            if self.next >= len(self.lines):
                self.message = "End of file. Home goes back to the top, Up goes back one line"
                return
            index = self.next
            self.next += 1
            self.now = self.lines[index][1]
            self.start(index, pressed)
        elif key == "up":
            self.next = max(0, self.next - 1)
        elif key == "down":
            self.next = min(len(self.lines), self.next + 1)
        elif key == "home":
            self.next = 0
        else:
            return
        # A line you are already waiting for comes before the ones after it.
        behind = self.waiting and not isinstance(self.waiting[0], tuple)
        self.renderer.aim(self.waiting[0] if behind else self.next)

    def draw(self):
        width, height = shutil.get_terminal_size()
        width = max(20, width - 1)
        rows = []

        def add(label, text, style="", most=3):
            wrapped = textwrap.wrap(text, width - 8) or [""]
            for i, part in enumerate(wrapped[:most]):
                rows.append((f"{label if i == 0 else '':<8}{part}", style))

        if self.typing:
            rows.append((" TYPE MODE   Enter = speak   Esc = stop"
                         + ("   Tab = back to the file" if self.lines else ""), "30;43"))
        else:
            rows.append((" FILE MODE   Space = next line   Esc = stop   Tab = type"
                         "   L = latch   Arrows = move", "30;42"))
        if self.player.loop:
            rows.append((" LATCHED     " + ("Ctrl+R" if self.typing else "R") + " = release",
                         "37;41"))
        rows.append(("", ""))
        add("NOW" if self.player.busy or self.waiting else "LAST", self.now, "1;36")
        rows.append(("", ""))
        if self.next < len(self.lines):
            number, text, verse = self.lines[self.next]
            add("NEXT", text, "1;33")
            add("", f"line {number}" + (", new verse" if verse else ""), "2")
            for number, text, verse in self.lines[self.next + 1: self.next + 4]:
                if verse:
                    rows.append(("", ""))
                add("", text, "2", 1)
        elif self.lines:
            add("NEXT", "-- end of file --", "1;33")
        rows.append(("", ""))
        if self.typing:
            add("TYPE>", self.draft[-(width - 8) * 2:] + "_", "1")
            rows.append(("", ""))
        if self.message:
            add("", self.message, "1;31")
        ready = sum(1 for i in range(len(self.lines)) if i in self.renderer.ready)
        info = f"prepared {ready}/{len(self.lines)}"
        if self.delay is not None:
            info += f"   last delay {self.delay:.0f} ms"
        if self.player.dropouts:
            info += f"   sound dropouts {self.player.dropouts}"
        add("", info, "2")
        text = "\r\n".join(f"\x1b[{style}m{row[:width]}\x1b[0m\x1b[K"
                           for row, style in rows[:height - 1])
        sys.stdout.write("\x1b[H" + text + "\x1b[J")
        sys.stdout.flush()


# ---------------------------------------------------------------- start-up

def read_lyrics(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", "replace")
    lines, verse = [], False
    for number, line in enumerate(text.splitlines(), 1):
        line = " ".join(line.split())
        if line:
            lines.append((number, line, verse and bool(lines)))
        verse = not line
    return lines


def find_voice(choice):
    if choice:
        path = Path(choice)
        if not path.is_file():
            path = HERE / "voices" / (choice if choice.endswith(".onnx") else choice + ".onnx")
        if not path.is_file():
            sys.exit(f"Voice not found: {choice}")
    else:
        found = sorted((HERE / "voices").glob("*.onnx"))
        if not found:
            sys.exit(f"No voice yet. Put a Piper voice (NAME.onnx and NAME.onnx.json) "
                     f"in {HERE / 'voices'}")
        if len(found) > 1:
            sys.exit("More than one voice in the voices folder. Pick one with --voice:\n  "
                     + "\n  ".join(p.stem for p in found))
        path = found[0]
    if not Path(f"{path}.json").is_file():
        sys.exit(f"The voice's settings file is missing: {path}.json")
    return path


def save_wavs(folder, lines, singer):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, (_, text, _) in enumerate(lines, 1):
        path = folder / f"{i:03d}.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(singer.rate)
            out.writeframes((singer.render(text) * 32767).astype("<i2").tobytes())
        print(path, text)


def main():
    parser = argparse.ArgumentParser(description="Speak or sing lyrics live with Piper.")
    parser.add_argument("file", nargs="?", help="lyrics, one line per press of the space bar")
    parser.add_argument("--voice", help="voice name in the voices folder, or path to a .onnx")
    parser.add_argument("--hold", type=float, default=3.0,
                        help="how many times longer to hold vowels (default 3, 1 = off)")
    parser.add_argument("--slow", type=float, default=1.0,
                        help="slow down all of the speech, consonants too (default 1)")
    parser.add_argument("--scream", type=float, default=0.6, metavar="AMOUNT",
                        help="strength for lines that start with ! (0 to 1, default 0.6)")
    parser.add_argument("--scream-all", action="store_true", help="scream every line")
    parser.add_argument("--latch", type=float, default=250, metavar="MS",
                        help="length of the sound that L holds, in ms (default 250)")
    parser.add_argument("--volume", type=float, default=0.9, help="0 to 1 (default 0.9)")
    parser.add_argument("--device", help="sound output: number or part of its name")
    parser.add_argument("--latency", default="low",
                        help="sound buffer in ms; raise it (try 60) if the sound crackles")
    parser.add_argument("--list-devices", action="store_true", help="show sound outputs")
    parser.add_argument("--save", metavar="FOLDER",
                        help="write one WAV per line to FOLDER instead of performing")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_output_channels"]:
                print(f"{i:3}  {dev['name']}  ({sd.query_hostapis(dev['hostapi'])['name']})")
        return
    if not 1 <= args.hold <= 20 or not 0.2 <= args.slow <= 5 or not 0 <= args.volume <= 1:
        parser.error("use --hold 1 to 20, --slow 0.2 to 5, --volume 0 to 1")
    if not 30 <= args.latch <= 5000:
        parser.error("use --latch 30 to 5000")
    if not 0 <= args.scream <= 1:
        parser.error("use --scream 0 to 1")
    if args.device and args.device.isdigit():
        args.device = int(args.device)
    if args.latency not in ("low", "high"):
        try:
            args.latency = float(args.latency) / 1000
        except ValueError:
            parser.error("--latency is a number of milliseconds")

    try:
        lines = read_lyrics(args.file) if args.file else []
    except OSError as exc:
        sys.exit(f"Cannot read the lyrics: {exc}")
    if args.file and not lines:
        sys.exit("That file has no lyrics in it.")
    if args.save and not lines:
        parser.error("--save needs a lyrics file")
    model = find_voice(args.voice)
    logging.disable(logging.CRITICAL)  # library warnings would garble the screen
    print("Loading the voice...", flush=True)
    singer = Singer(model, args.hold, args.slow, args.volume, args.scream, args.scream_all)
    if args.save:
        save_wavs(args.save, lines, singer)
        return
    if not sys.stdin.isatty():
        sys.exit("Run this in a terminal window.")
    if os.name == "nt":
        os.system("")  # turns on colour codes in older Windows consoles
        sys.stdout.reconfigure(errors="replace")
    Show(lines, singer, args).run()


if __name__ == "__main__":
    main()
