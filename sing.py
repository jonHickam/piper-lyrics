#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 jonHickam
"""Speak or "sing" lyrics live with a Piper voice. See README.md for keys and setup."""
from __future__ import annotations

import argparse
import configparser
import logging
import os
import queue
import re
import shutil
import signal
import sys
import textwrap
import threading
import time
import wave
from collections import deque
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


def resample(x, old, new):
    if old == new or not len(x):
        return x
    where = np.arange(int(len(x) * new / old)) * old / new
    return np.interp(where, np.arange(len(x)), x).astype(np.float32)


def loudness_and_pitch(x, sr):
    """Per 10 ms hop: how loud it is, how strongly pitched (0 to 1), and the period."""
    hop, win = sr // 100, sr // 25
    lo, hi = sr // 400, sr // 70  # pitch periods for 400 Hz down to 70 Hz
    count = len(x) // hop
    padded = np.concatenate([np.zeros(win // 2), x, np.zeros(win + hi)])
    rms, pitched, period = np.zeros(count), np.zeros(count), np.zeros(count)
    for i in range(count):
        seg = padded[i * hop: i * hop + win + hi]
        a = seg[:win]
        energy = np.concatenate([[0.0], np.cumsum(seg * seg)])
        rms[i] = np.sqrt(energy[win] / win)
        lags = np.correlate(seg, a, "valid")[lo:hi]
        other = (energy[win:] - energy[:-win])[lo:hi]
        score = lags / np.sqrt(energy[win] * other + 1e-9)
        pitched[i] = np.max(score)
        period[i] = lo + np.argmax(score)
    return rms, pitched, period


def vowel_mask(x, sr):
    """Per 10 ms hop: True where the sound is loud and pitched, so it can be held."""
    rms, pitched, _ = loudness_and_pitch(x, sr)
    if not len(rms):
        return np.zeros(0, bool)
    mask = (pitched > 0.7) & (rms > 0.3 * np.percentile(rms, 95))
    # Leave the edges of each vowel alone, so attacks and consonants stay crisp.
    inner = mask.copy()
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    return inner


def hold_vowels(x, sr, hold):
    """Make vowels `hold` times longer at the same pitch; copy the rest unchanged."""
    win, search, hop = sr // 25, sr // 100, sr // 100
    step = win // 2
    if hold <= 1 or len(x) < 2 * win:
        return x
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


# ---------------------------------------------------------------- vocoder

CHORD = 0.03     # seconds; notes this close together sing the same word
CUT = 0.12       # seconds; how long a word rings on when the next one starts
NOTES = "C C# D D# E F F# G G# A A# B".split()


def split_words(line):
    """The words of a line, one per note. A hyphen splits a word over two notes."""
    return re.findall(r"[^\W_]+(?:['\u2019][^\W_]+)*", line)


class WordShape:
    """One word, taken apart so that it can be sung at any pitch and held.

    Every 5 ms it stores the shape of the mouth as a filter. Pitched parts are rebuilt
    by sending pulses at the note's pitch through it. The other consonants are kept.
    """

    def __init__(self, x, sr):
        self.hop = sr // 200
        self.size = 256
        while self.size < 0.03 * sr:
            self.size *= 2
        rms, pitched, period = loudness_and_pitch(x, sr)
        frames = max(2, len(x) // self.hop + 1)
        at = np.arange(frames) / 2  # those measurements are 10 ms apart
        if not len(rms) or np.max(rms) < 1e-5:
            x, rms, pitched, period = np.zeros(1), np.zeros(1), np.zeros(1), np.ones(1)
        voiced = ((pitched > 0.6) & (rms > 0.05 * np.max(rms))).astype(float)
        self.pitched = np.sum(voiced) / 100  # seconds
        if self.pitched < 0.05:  # whispered: sing its loudest part all the same
            low = np.abs(band(x, sr, 200, 1500)) if len(x) > 1 else x
            size = sr // 100
            low = np.array([np.sum(low[i * size: (i + 1) * size]) for i in range(len(rms))])
            middle = int(np.argmax(np.convolve(low, np.ones(5), "same")))
            voiced[max(0, middle - 3): middle + 4] = 1
        self.voiced = np.interp(at, np.arange(len(voiced)), voiced)
        loud = np.interp(at, np.arange(len(rms)), rms)

        win = int(0.025 * sr)
        padded = np.concatenate([np.zeros(win // 2), x, np.zeros(win + self.hop * 2)])
        rows = np.arange(frames)[:, None] * self.hop + np.arange(win)
        seen = padded[np.minimum(rows, len(padded) - 1)] * np.hanning(win)
        spectrum = np.log(np.abs(np.fft.rfft(seen, self.size)) + 1e-5)
        # Smooth over the peaks of the spoken pitch, so none of it is left behind.
        spoken = np.median(period[voiced > 0]) if voiced.any() else sr / 150
        keep = min(max(8, int(0.6 * spoken)), self.size // 2)
        target = spectrum
        for _ in range(10):
            cepstrum = np.fft.irfft(target)
            cepstrum[:, keep:self.size - keep + 1] = 0
            smooth = np.fft.rfft(cepstrum).real
            target = np.maximum(spectrum, smooth)
        cepstrum[:, 1:keep] *= 2      # starts at once, so it adds no delay
        cepstrum[:, keep:] = 0
        shape = np.exp(np.fft.rfft(cepstrum))
        power = np.fft.irfft(shape)
        shape *= (loud / np.sqrt(np.sum(power * power, 1) + 1e-12))[:, None]

        shape[:, 0] = 0  # a constant offset is not sound, and thumps as it starts
        # Hold the last vowel: the last clear peak in loudness below 3 kHz.
        self.hold = None
        freq = np.fft.rfftfreq(self.size, 1 / sr)
        vowel = np.sum(np.abs(shape[:, (freq > 250) & (freq < 3000)]) ** 2, 1) ** 0.5
        vowel = np.convolve(vowel * self.voiced, np.hanning(9) / 4, "same")
        level = 1.0
        if voiced.any():
            peaks = [i for i in range(1, frames - 1) if self.voiced[i] > 0.99
                     and vowel[i] >= vowel[i - 1] and vowel[i] > vowel[i + 1]
                     and vowel[i] > 0.4 * np.max(vowel)]
            self.hold = peaks[-1] if peaks else int(np.argmax(vowel))
            self.voiced[self.hold] = 1
            level = loud[self.hold]
        gain = min(0.14 / max(level, 1e-4), 0.9 / max(np.max(np.abs(x)), 1e-4))
        self.shape = (shape * gain).astype(np.complex64)
        self.sound = (x * gain).astype(np.float32)
        self.frames = frames
        self.rate = sr

    def level(self, pitch):
        """How much louder or softer to sing, so that high notes do not get lost."""
        if self.hold is None:
            return 1.0
        tones = np.arange(pitch, self.rate / 2, pitch) * self.size / self.rate
        heard = np.interp(tones, np.arange(self.shape.shape[1]),
                          np.abs(self.shape[self.hold]))
        loud = np.sqrt(2 * np.sum(heard ** 2) * pitch / self.rate)
        return float(np.clip((0.14 / max(loud, 1e-6)) ** 0.8, 0.5, 8))


class SungWord:
    """A word that is sounding now, on one note or on a chord."""

    def __init__(self, data, rate, started, offset):
        self.data, self.rate, self.started = data, rate, started
        self.wait = offset      # samples until it starts
        self.at = 0.0           # place in the word, in 5 ms steps
        self.notes = {}         # note -> [samples to its next pulse, loudness, pitch's level]
        self.held = True
        self.release_in = None  # samples until the note ends
        self.cut = None         # samples left before the next word has replaced it
        self.tail = np.zeros(data.size, np.float32)

    def add(self, note, velocity, offset):
        if note not in self.notes:
            level = self.data.level(440 * 2 ** ((note - 69) / 12))
            self.notes[note] = [offset, 0.25 + 0.75 * velocity / 127, level]

    def release(self, offset):
        if self.held and self.release_in is None:
            self.release_in = offset

    def _path(self, frames):
        """Where in the word each sample of this block is."""
        data = self.data
        wait, self.wait = min(self.wait, frames), max(0, self.wait - frames)
        until = frames if self.release_in is None else min(self.release_in, frames)
        until = max(until, wait) if self.held else wait
        path = np.zeros(frames + 1)
        steps = self.at + np.arange(until - wait + 1) / data.hop
        if self.held and data.hold is not None:
            steps = np.minimum(steps, max(data.hold, self.at))
        path[wait: until + 1] = steps
        path[until:] = steps[-1] + np.arange(frames - until + 1) / data.hop
        if self.release_in is not None:
            self.release_in -= frames
            if self.release_in <= 0:
                self.held, self.release_in = False, None
        self.at = path[-1]
        return path[:frames], wait

    def render(self, frames):
        """The next samples, and whether the word is over."""
        data = self.data
        path, wait = self._path(frames)
        last = data.frames - 1
        place = np.minimum(path, last - 1e-6)
        voiced = np.interp(place, np.arange(data.frames), data.voiced)
        out = np.zeros(frames + data.size, np.float32)
        out[:data.size] = self.tail
        level = np.mean([gain for _, gain, _ in self.notes.values()]) if self.notes else 1
        # Consonants with no pitch: the word's own sound.
        own = np.interp(path * data.hop, np.arange(len(data.sound)), data.sound, right=0)
        own *= (1 - voiced) * level
        own[:wait] = 0
        out[:frames] += own
        # Pitched parts: pulses at each note's pitch, through the shape of the mouth.
        times, loud = [], []
        for note, state in self.notes.items():
            period = self.rate / (440 * 2 ** ((note - 69) / 12))
            hits = np.arange(state[0], frames, period)
            state[0] += len(hits) * period - frames
            times.append(hits)
            loud.append(np.full(len(hits), state[1] * state[2]
                                * (period / len(self.notes)) ** 0.5))
        if times:
            times, loud = np.concatenate(times), np.concatenate(loud)
            whole = times.astype(int)
            loud = loud * voiced[whole] * (path[whole] < last)
            use = loud > 1e-5
            times, whole, loud = times[use], whole[use], loud[use]
        if len(times):
            low = place[whole].astype(int)
            part = (place[whole] - low)[:, None]
            shape = data.shape[low] * (1 - part) + data.shape[low + 1] * part
            turn = -2j * np.pi / data.size * (times - whole)[:, None]
            shape = shape * np.exp(turn * np.arange(shape.shape[1])) * loud[:, None]
            for at, pulse in zip(whole, np.fft.irfft(shape, data.size)):
                out[at: at + data.size] += pulse
        self.tail = out[frames:].copy()
        done = self.at >= last and np.max(np.abs(self.tail)) < 1e-4
        sound = out[:frames]
        if self.cut is not None:
            full = CUT * self.rate
            sound = sound * np.clip((self.cut - np.arange(frames)) / full, 0, 1)
            self.cut -= frames
            done = done or self.cut <= 0
        return sound, done


class Vocoder:
    """Sings the next word on every note. Notes come from the MIDI thread, by time."""

    def __init__(self, notify):
        self.notify = notify
        self.events = deque()   # (time, note, velocity or 0 for the end of a note)
        self.words = []         # the text of every word in the file
        self.shapes = {}        # text -> WordShape
        self.next = 0
        self.loop = False
        self.sounding = []      # oldest first
        self.silence = False
        self.last_note = 48

    def note(self, when, note, velocity):
        self.events.append((when, note, velocity))

    def stop(self):
        self.events.clear()
        self.silence = True

    def render(self, frames, rate, now):
        if self.silence:
            self.silence = False
            for word in self.sounding:
                word.release(0)
                word.cut = min(word.cut or 1e9, int(0.02 * rate))
        while self.events:
            when, note, velocity = self.events.popleft()
            # Everything is one block late, so the rhythm between the notes is exact.
            offset = int(min(max(frames - (now - when) * rate, 0), frames - 1))
            if velocity:
                self._start(when, note, velocity, offset, rate)
            else:
                self._end(note, offset)
        if not self.sounding:
            return None
        out = np.zeros(frames, np.float32)
        for word in list(self.sounding):
            sound, done = word.render(frames)
            out += sound
            if done:
                self.sounding.remove(word)
        return out

    def _start(self, when, note, velocity, offset, rate):
        self.last_note = note
        newest = self.sounding[-1] if self.sounding else None
        if newest and newest.cut is None and when - newest.started < CHORD:
            newest.add(note, velocity, offset)
            return
        if self.next >= len(self.words):
            if not self.loop or not self.words:
                self.notify("sung", None, note)
                return
            self.next = 0
        index = self.next
        self.next += 1
        for word in self.sounding:
            word.release(offset)
            if word.cut is None:
                word.cut = int(CUT * rate) + offset
        data = self.shapes.get(self.words[index])
        if data is not None:
            word = SungWord(data, rate, when, offset)
            word.add(note, velocity, offset)
            self.sounding.append(word)
        self.notify("sung", (index, when, data is not None), note)

    def _end(self, note, offset):
        for word in self.sounding:
            if note in word.notes and word.held and word.release_in is None:
                if len(word.notes) > 1:
                    del word.notes[note]
                else:
                    word.release(offset)
                return


class MidiInput:
    """Listens to MIDI inputs through Windows itself, so there is nothing to install."""

    def __init__(self, choice, channel, on_note):
        self.channel, self.on_note = channel, on_note
        self.handles, self.names, self.failed = [], [], []
        if os.name != "nt":
            return
        import ctypes
        self.api = ctypes.WinDLL("winmm")
        handle = ctypes.c_void_p
        self.api.midiInOpen.argtypes = [ctypes.POINTER(handle), ctypes.c_uint, handle,
                                        handle, ctypes.c_uint]
        for name in ("midiInStart", "midiInStop", "midiInReset", "midiInClose"):
            getattr(self.api, name).argtypes = [handle]
        kind = ctypes.WINFUNCTYPE(None, handle, ctypes.c_uint, handle, handle, handle)
        self.callback = kind(self._message)  # kept, or it would be thrown away
        for number, name in enumerate(self.inputs()):
            if choice and choice.lower() not in name.lower():
                continue
            port = handle()
            error = self.api.midiInOpen(ctypes.byref(port), number,
                                        ctypes.cast(self.callback, handle), None, 0x30000)
            if error or self.api.midiInStart(port):
                self.failed.append(name)
            else:
                self.handles.append(port)
                self.names.append(name)

    @staticmethod
    def inputs():
        """The names of the MIDI inputs that are plugged in now."""
        if os.name != "nt":
            return []
        import ctypes

        class Caps(ctypes.Structure):
            _fields_ = [("maker", ctypes.c_ushort), ("product", ctypes.c_ushort),
                        ("version", ctypes.c_uint), ("name", ctypes.c_wchar * 32),
                        ("support", ctypes.c_uint)]

        api, names = ctypes.WinDLL("winmm"), []
        for number in range(api.midiInGetNumDevs()):
            caps = Caps()
            api.midiInGetDevCapsW(ctypes.c_size_t(number), ctypes.byref(caps),
                                  ctypes.sizeof(caps))
            names.append(caps.name)
        return names

    def _message(self, port, kind, _, data, stamp):
        if kind != 0x3C3:  # only short messages; no clock or start and stop
            return
        data = data or 0
        status, note, velocity = data & 0xFF, data >> 8 & 0x7F, data >> 16 & 0x7F
        if self.channel and (status & 0x0F) + 1 != self.channel:
            return
        if status & 0xF0 == 0x90:
            self.on_note(time.perf_counter(), note, velocity)
        elif status & 0xF0 == 0x80:
            self.on_note(time.perf_counter(), note, 0)

    def close(self):
        self.on_note = lambda *_: None
        for port in self.handles:
            self.api.midiInStop(port)
            self.api.midiInReset(port)
            self.api.midiInClose(port)
        self.handles = []


# ---------------------------------------------------------------- voice

class Singer:
    """A loaded voice. Speaking is slow and shaping is quick, so they are separate."""

    def __init__(self, model):
        from piper_tts import PiperVoice

        self.voice = PiperVoice.load(model)
        self.rate = self.voice.config.sample_rate
        self.top = None   # fastest speed this voice can reach, once measured
        self.speak("ready", 1)  # the first sentence is slow, so get it over with now

    def speak(self, text, speed):
        scale = 1 if speed == 1 else self._scale(speed)
        return [trim_silence(x, self.rate) for x in self._piper(text.lstrip("! "), scale)]

    def _piper(self, text, scale):
        from piper_tts import SynthesisConfig

        config = SynthesisConfig(length_scale=self.voice.config.length_scale * scale)
        return [chunk.audio_float_array for chunk in self.voice.synthesize(text, config)]

    def _scale(self, speed):
        """The Piper setting that really gives `speed`.

        Piper never makes a sound shorter than a minimum, so its own scale is far from
        exact, and has a limit. Measure this voice once, on first use, to correct it.
        """
        if self.top is None:
            text = "Every wire and every tune will carry me along the river"
            self.scales = np.array([0.05, 0.4, 0.7, 1, 2, 5])
            self.lengths = np.array([np.mean([sum(map(len, self._piper(text, scale)))
                                              for _ in range(3 if scale <= 2 else 1)])
                                     for scale in self.scales])
            self.lengths = np.maximum.accumulate(self.lengths / self.lengths[3])
            self.top = 1 / self.lengths[0]
        wanted = 1 / speed
        if wanted > self.lengths[-1]:  # a straight line from here on
            slope = np.diff(self.lengths)[-1] / np.diff(self.scales)[-1]
            return self.scales[-1] + (wanted - self.lengths[-1]) / slope
        return float(np.interp(wanted, self.lengths, self.scales))

    def shape(self, text, sentences, args):
        """Returns the sound, and where each sentence after the first one starts."""
        amount = args.scream if args.scream_all or text.startswith("!") else 0
        gap = np.zeros(int(self.rate * args.gap / 1000), np.float32)
        parts, starts, size = [], [], 0
        for sound in sentences:
            if parts:
                parts.append(gap)
                starts.append(size + len(gap))
                size += len(gap)
            parts.append(scream(hold_vowels(sound, self.rate, args.hold), self.rate, amount))
            size += len(parts[-1])
        sound = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)
        return sound, starts


class Prepared:
    """Sound that is ready to play, and which version of the settings it was made with."""

    def __init__(self, audio, starts, rate, version):
        self.audio, self.starts, self.rate, self.version = audio, starts, rate, version


class Renderer(threading.Thread):
    """Prepares sound in the background: typed text first, then the lines ahead."""

    def __init__(self, singer, lines, args, notify):
        super().__init__(daemon=True)
        self.singer, self.args, self.notify = singer, args, notify
        self.texts = [text for _, text, _ in lines]
        self.ready = {}    # line text, or ("typed", n) -> Prepared
        self.spoken = {}   # line text -> (voice, speed, sentences), before shaping
        self.typed = []    # [(key, text)]
        self.next = 0
        self.version = 0
        self.new_voice = None
        self.vocoder = None   # set while its words are wanted
        self.shapes = {}      # word -> WordShape, shared with the vocoder
        self.word_keys = {}   # word -> (voice, speed, rate) its shape was made with
        self.rate = singer.rate
        self.wake = threading.Condition()

    def aim(self, index):
        with self.wake:
            self.next = index
            self.wake.notify()

    def say(self, key, text):
        with self.wake:
            self.typed.append((key, text))
            self.wake.notify()

    def settings_changed(self):
        """Redo every line. The old sound stays playable until its new one is ready."""
        with self.wake:
            self.version += 1
            self.wake.notify()

    def use_voice(self, model):
        with self.wake:
            self.new_voice = model
            self.wake.notify()

    def use_lines(self, lines):
        with self.wake:
            self.texts = [text for _, text, _ in lines]
            self.next = 0
            keep = set(self.texts)
            for store in (self.ready, self.spoken):
                for key in [k for k in store if k not in keep]:
                    del store[key]
            self.wake.notify()

    def use_words(self, vocoder, rate):
        """Prepare the vocoder's words, before anything else. None goes back to lines."""
        with self.wake:
            self.vocoder, self.rate = vocoder, rate
            self.wake.notify()

    def words_prepared(self):
        return sum(1 for word in self.vocoder.words if self._word_fresh(word))

    def _word_key(self):
        return self.singer, self.args.speed, self.rate

    def _word_fresh(self, word):
        return self.word_keys.get(word) == self._word_key()

    def _sing(self, word):
        key = self._word_key()
        try:
            shape = None
            for _ in range(4):  # Piper varies, and some takes are too whispery to hold
                sounds = self.singer.speak(word, key[1])
                sound = np.concatenate(sounds) if sounds else np.zeros(0, np.float32)
                take = WordShape(resample(sound, self.singer.rate, key[2]), key[2])
                if shape is None or take.pitched > shape.pitched:
                    shape = take
                if shape.pitched >= 0.08:
                    break
            error = ""
        except Exception as exc:  # one bad word must not end the show
            shape, error = None, f"Could not sing {word}: {exc}"
        self.shapes[word] = shape
        self.word_keys[word] = key
        self.notify("word", word, error)

    def prepared(self):
        return sum(1 for text in self.texts if self._fresh(text))

    def _fresh(self, text):
        entry = self.ready.get(text)
        return entry is not None and entry.version == self.version

    def _job(self):
        if self.new_voice:
            model, self.new_voice = self.new_voice, None
            return "voice", model
        if self.typed:
            return self.typed.pop(0)
        if self.vocoder:
            words, at = self.vocoder.words, self.vocoder.next
            for word in words[at:] + words[:at]:
                if not self._word_fresh(word):
                    return ("sing",), word
        for text in self.texts[self.next:] + self.texts[:self.next]:
            if not self._fresh(text):
                return text, text
        return None

    def run(self):
        while True:
            with self.wake:
                job = self._job()
                while job is None:
                    self.wake.wait()
                    job = self._job()
                version, args = self.version, argparse.Namespace(**vars(self.args))
            key, text = job
            if key == "voice":
                self._load(text)
                continue
            if key == ("sing",):
                self._sing(text)
                continue
            error = ""
            try:
                audio, starts = self._make(text, args)
            except Exception as exc:  # one bad line must not end the show
                audio, starts = np.zeros(0, np.float32), []
                error = f"Could not speak that: {exc}"
            with self.wake:
                if isinstance(key, tuple) or key in self.texts:
                    self.ready[key] = Prepared(audio, starts, self.singer.rate, version)
            self.notify("ready", key, error)

    def _make(self, text, args):
        voice, speed, sentences = self.spoken.get(text, (None, None, None))
        if voice is not self.singer or speed != args.speed:
            sentences = self.singer.speak(text, args.speed)
            if text in self.texts:
                self.spoken[text] = (self.singer, args.speed, sentences)
        return self.singer.shape(text, sentences, args)

    def _load(self, model):
        try:
            self.singer = Singer(model)
        except Exception as exc:
            self.notify("voice", None, f"Could not load that voice: {exc}")
            return
        self.settings_changed()
        self.notify("voice", model, "")


# ---------------------------------------------------------------- sound output

class Player:
    """One output stream that stays open, so a key press only swaps the sound in."""

    def __init__(self, rate, args, notify):
        import sounddevice as sd

        device, latency = args.device, args.latency
        if latency not in ("low", "high"):
            latency = latency / 1000
        self.notify = notify
        self.volume = args.volume
        self.current = None   # [audio, position, key time or None, sentence starts]
        self.queued = None    # [the next sound, samples of silence left before it]
        self.stop_at = None   # position in the current sound where reading pauses
        self.rest = None      # a sound that is paused between two sentences
        self.fading = None    # what was cut off, faded out over 10 ms
        self.last = None      # the most recent sound, which a latch can grab
        self.loop = None      # [audio, position] while latched
        self.loop_fading = None
        self.loop_left = None  # [samples left, all of them] while it fades out
        self.loop_source = None  # (audio, end), to change the length while it plays
        self.paused = None    # the rest of a line that was latched part way
        self.dropouts = 0
        self.vocoder = None   # sings along when MIDI mode is on
        self.rate = rate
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

    def close(self):
        self.stream.close()

    def fit(self, audio, rate):
        return resample(audio, rate, self.rate)

    def play(self, entry, pressed, gap=0):
        """Play it now, or after `gap` seconds of silence. Returns the sound's own record."""
        starts = [int(at * self.rate / entry.rate) for at in entry.starts]
        item = [self.fit(entry.audio, entry.rate), 0, pressed, starts]
        self.paused = self.stop_at = self.rest = None
        if gap:
            self.queued = [item, int(gap * self.rate)]
        else:
            self.queued = None
            self.last = item
            self.fading, self.current = self.current, item
        return item

    def stop(self):
        self.paused = self.stop_at = self.rest = self.queued = None
        self.fading, self.current = self.current, None

    def drop_queued(self):
        """Cancel a sound that has not started yet. Returns whether there was one."""
        queued, self.queued = self.queued, None
        return queued is not None

    def pause_at_sentence(self):
        """Pause at the next sentence, if this sound holds another one."""
        item = self.current or self.paused
        if item:
            self.stop_at = next((at for at in item[3] if at > item[1]), None)

    def resume(self):
        """Carry on with a sound that was paused between sentences."""
        item, self.rest = self.rest, None
        if item:
            item[2] = None
            self.last = self.current = item
        return item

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
        self.loop_source = (source[0], source[1])
        self.loop_left = None
        self.loop = [loop, 0]
        return True

    def relatch(self, seconds):
        """Change the length of a sound that is being held."""
        if self.loop and not self.loop_left:
            loop = make_loop(*self.loop_source, self.rate, seconds)
            if loop is not None:
                self.loop_fading, self.loop = self.loop, [loop, 0]

    def release(self):
        """End the held sound at once and carry on with a line that was waiting."""
        held, left = self.loop, self.loop_left  # the sound thread may clear these
        if held and left:  # part way through a fade it is already quieter
            held = [held[0] * max(0, left[0] / left[1]), held[1]]
        self.loop_fading = held
        self.loop = self.loop_left = None
        self._carry_on()

    def fade(self, repeats):
        """Let the held sound die away over some repeats, then carry on."""
        held = self.loop
        if held and not self.loop_left:
            size = len(held[0]) * repeats
            self.loop_left = [size, size]

    def _carry_on(self):
        paused, self.paused = self.paused, None
        if paused and paused[1] < len(paused[0]):
            paused[2] = None
            self.last = self.current = paused

    @property
    def busy(self):
        return self.current is not None or self.queued is not None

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
                left = None if ending else self.loop_left
                if left:
                    part *= np.clip((left[0] - np.arange(frames)) / left[1], 0, 1)
                    left[0] -= frames
                    if left[0] <= 0:
                        self.loop = self.loop_left = None
                        self._carry_on()
                        self.notify("faded", None, "")
                held[1] = at + frames
                out[:, 0] += part
        queued = self.queued
        if queued and not self.loop:
            queued[1] -= frames
            if queued[1] <= 0:
                self.queued = None
                self.last = self.current = queued[0]
        now = self.current
        if now is not None:
            self._line(now, out, frames, up, when)
        if self.vocoder:
            sung = self.vocoder.render(frames, self.rate, time.perf_counter())
            if sung is not None:
                out[:, 0] += sung
        out *= self.volume
        # A line sung over a held sound can be too loud together: round it off.
        over = np.abs(out) > 0.95
        if over.any():
            out[over] = np.sign(out[over]) * (
                0.95 + 0.05 * np.tanh((np.abs(out[over]) - 0.95) / 0.05))

    def _line(self, now, out, frames, up, when):
        audio, at, pressed, _ = now
        stop = self.stop_at
        pausing = stop is not None and stop <= at + frames
        end = stop if pausing else at + frames
        part = audio[at: end]
        if pressed is None:  # carrying on after a latch
            part = part.copy()
            part[:len(up)] *= up[:len(part)]
            now[2] = 0
        out[:len(part), 0] += part
        now[1] = end
        if at == 0 and pressed:
            ahead = when.outputBufferDacTime - when.currentTime
            if not 0 < ahead < 2:
                ahead = self.stream.latency
            self.notify("sound", (time.perf_counter() - pressed + ahead) * 1000, "")
        if pausing and self.current is now:
            self.stop_at = self.current = None
            self.rest = now
            self.notify("paused", now, "")
        elif now[1] >= len(audio) and self.current is now:
            self.current = None
            self.notify("done", now, "")


# ---------------------------------------------------------------- keyboard

class Keyboard(threading.Thread):
    """Sends ("key", name, time) events, blocking on the console so nothing is polled."""

    WINDOWS = {"H": "up", "P": "down", "G": "home", "K": "left", "M": "right"}
    UNIX = {"[A": "up", "[B": "down", "[H": "home", "OA": "up", "OB": "down",
            "OH": "home", "[1~": "home", "[D": "left", "[C": "right", "OD": "left",
            "OC": "right"}
    PLAIN = {" ": "space", "\t": "tab", "\r": "enter", "\n": "enter", "\x1b": "esc",
             "\x08": "backspace", "\x7f": "backspace", "\x03": "quit",
             "\x0c": "latch", "\x12": "release", "\x06": "fade",
             "\x10": "settings"}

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

def stepped(value, way, step, low, high):
    return round(min(high, max(low, value + way * step)), 3)


class Settings:
    """Everything that can be changed during the show. Values live in `args`."""

    # Letters that jump to a setting. L, R and F are taken: latch, release and fade.
    KEYS = {"hold": "H", "speed": "S", "gap": "G", "scream": "C", "scream_all": "E", "latch": "T",
            "fade": "D", "volume": "V", "voice": "O", "file": "Y", "device": "U",
            "latency": "B"}

    def __init__(self, args, model):
        self.args = args
        self.at = 0
        self.voices = self._files(HERE / "voices", "*.onnx", model)
        files = set(self._files(HERE, "*.txt", args.file))
        if args.file:
            files.update(self._files(Path(args.file).resolve().parent, "*.txt", None))
        self.files = [None] + sorted(files)
        self.voice = Path(model).resolve()
        self.file = Path(args.file).resolve() if args.file else None
        import sounddevice as sd
        self.devices = {None: "normal output of this computer"}
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_output_channels"]:
                api = sd.query_hostapis(dev["hostapi"])["name"]
                self.devices[i] = f"{i}: {dev['name']} ({api})"
        if args.device not in self.devices:
            self.devices[args.device] = str(args.device)
        self.latencies = ["low", 20, 40, 60, 80, 100, 150, 200, 300]
        if args.latency not in self.latencies:
            self.latencies.append(args.latency)

    @staticmethod
    def _files(folder, pattern, current):
        found = {p.resolve() for p in folder.glob(pattern)}
        if current:
            found.add(Path(current).resolve())
        return sorted(found)

    def rows(self, top=None):
        a = self.args
        speed = f"{a.speed:g} x"
        if top and a.speed > top:
            speed += f"  (this voice's limit is about {top:.1f})"
        delay = a.latency if isinstance(a.latency, str) else f"{a.latency:g} ms"
        return [("hold", "Hold vowels", f"{a.hold:g} x"),
                ("speed", "Speed", speed),
                ("gap", "Gap in reading", f"{a.gap:g} ms"),
                ("scream", "Scream strength", f"{a.scream:g}"),
                ("scream_all", "Scream every line", "yes" if a.scream_all else "no"),
                ("latch", "Latch length", f"{a.latch:g} ms"),
                ("fade", "Fade length", f"{a.fade} repeats"),
                ("volume", "Volume", f"{a.volume * 100:.0f} %"),
                ("voice", "Voice", self.voice.stem),
                ("file", "Lyrics file", self.file.name if self.file else "none"),
                ("device", "Sound output", self.devices[a.device]),
                ("latency", "Sound buffer", delay)]

    def jump(self, letter):
        for i, (name, _, _) in enumerate(self.rows()):
            if self.KEYS[name] == letter.upper():
                self.at = i

    def change(self, way):
        """Move the chosen setting one step. Returns its name, or None if it cannot move."""
        a, name = self.args, self.rows()[self.at][0]
        before = (vars(a).copy(), self.voice, self.file)
        if name == "hold":
            a.hold = stepped(a.hold, way, 0.5, 1, 20)
        elif name == "speed":
            size = a.speed - 0.01 * (way < 0)
            a.speed = stepped(a.speed, way, 0.05 if size < 0.5 else 0.1 if size < 2 else 0.5,
                              0.1, 4)
        elif name == "gap":
            a.gap = stepped(a.gap, way, 50, 0, 5000)
        elif name == "scream":
            a.scream = stepped(a.scream, way, 0.1, 0, 1)
        elif name == "scream_all":
            a.scream_all = not a.scream_all
        elif name == "latch":
            size = a.latch - (way < 0)
            a.latch = stepped(a.latch, way, 10 if size < 100 else 25 if size < 1000 else 250,
                              30, 5000)
        elif name == "fade":
            a.fade = stepped(a.fade, way, 1, 1, 50)
        elif name == "volume":
            a.volume = stepped(a.volume, way, 0.05, 0, 1)
        elif name == "voice":
            self.voice = self._cycle(self.voices, self.voice, way)
        elif name == "file":
            self.file = self._cycle(self.files, self.file, way)
        elif name == "device":
            a.device = self._cycle(list(self.devices), a.device, way)
        elif name == "latency":
            a.latency = self._cycle(self.latencies, a.latency, way)
        return name if before != (vars(a), self.voice, self.file) else None

    @staticmethod
    def _cycle(choices, current, way):
        if not choices:
            return current
        if current not in choices:
            return choices[0]
        return choices[(choices.index(current) + way) % len(choices)]

    def lines(self):
        """The settings that can change during the show, as lines for the config file."""
        a = self.args
        return [f"lyrics = {self._short(self.file, HERE) if self.file else ''}",
                f"voice = {self._short(self.voice, HERE / 'voices')}",
                f"hold = {a.hold:g}", f"speed = {a.speed:g}", f"gap = {a.gap:g}",
                f"scream = {a.scream:g}", f"scream_all = {'yes' if a.scream_all else 'no'}",
                f"latch = {a.latch:g}", f"fade = {a.fade}", f"volume = {a.volume:g}",
                f"device = {'' if a.device is None else a.device}",
                f"latency = {a.latency if isinstance(a.latency, str) else format(a.latency, 'g')}"]

    @staticmethod
    def _short(path, folder):
        return path.name if path.parent == folder.resolve() else str(path)


class Show:
    def __init__(self, lines, singer, args, model):
        self.lines = lines          # [(line number in file, text, starts a verse)]
        self.args = args
        self.events = queue.Queue()
        self.settings = Settings(args, model)
        self.adjusting = False
        self.renderer = Renderer(singer, lines, args, self._notify)
        self.player = Player(singer.rate, args, self._notify)
        self.loaded = self.settings.voice
        self.vocoder = Vocoder(self._notify)
        self.vocoder.shapes = self.renderer.shapes
        self.vocoder.loop = args.loop
        self.midi = None            # the open MIDI inputs, in MIDI mode
        self.word_lines = []        # which line each word is in, and its place there
        self.sung = ""              # the last word, and its note
        self.find_words()
        self.mode = "type"          # or "line": one per press, "read": keeps going, "midi"
        self.reading = False        # read mode is under way
        self.pausing = False        # and will pause at the next sentence
        self.sound = None           # the player's record of the line being read
        self.draft = ""
        self.history = []           # phrases typed so far, oldest first
        self.recalled = 0           # place in the history; its end means the new phrase
        self.unsent = ""            # what was being typed before going back
        self.next = 0
        self.now = ""
        self.message = ""
        self.delay = None
        self.waiting = None         # (key, time pressed, line index) not prepared in time
        self.typed_count = 0
        self.last_space = self.last_quit = -10.0
        if args.mode != "type":
            if lines:
                self.mode = args.mode
            else:
                self.message = f"There is no lyrics file, so {args.mode} mode has to wait"
            if self.mode == "midi":
                self.midi_mode(True)

    @property
    def typing(self):
        return self.mode == "type"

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
                elif kind == "voice":
                    self.voice_loaded(value, extra)
                elif kind == "word" and extra:
                    self.message = extra
                elif kind == "sung":
                    self.word_sung(value, extra)
                elif kind == "sound":
                    self.delay = value
                elif kind == "done" and value is self.sound and self.reading:
                    if self.pausing:
                        self.reading = self.pausing = False
                    else:
                        self.read_next()
                elif kind == "paused" and value is self.sound:
                    self.reading = self.pausing = False
                if self.events.empty():
                    self.draw()
        finally:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
            keyboard.restore()
            if self.midi:
                self.midi.close()

    def find_words(self):
        words, self.word_lines = [], []
        for number, (_, text, _) in enumerate(self.lines):
            for place, word in enumerate(split_words(text)):
                words.append(word)
                self.word_lines.append((number, place))
        self.vocoder.next, self.vocoder.words = 0, words

    def midi_mode(self, on):
        """Listen to MIDI and sing its notes, or stop doing so."""
        if self.midi:
            self.midi.close()
            self.midi = None
        self.vocoder.stop()
        self.renderer.use_words(self.vocoder if on else None, self.player.rate)
        if on:
            self.player.vocoder = self.vocoder
            self.midi = MidiInput(self.args.midi, self.args.channel, self.vocoder.note)
            if os.name != "nt":
                self.message = "MIDI input works on Windows only. Space sings a word"
            elif self.midi.failed:
                self.message = ("Another program is using " + ", ".join(self.midi.failed))
            elif not self.midi.names:
                self.message = ("No MIDI input found. Plug it in, then press Tab until you "
                                "are back in MIDI mode")

    def word_sung(self, value, note):
        name = f"{NOTES[note % 12]}{note // 12 - 1}"
        if value is None:
            self.message = "No words left. Home goes back to the first one"
            return
        index, _, ready = value
        if index < len(self.vocoder.words):
            self.sung = f"{self.vocoder.words[index]}   ({name})"
        self.message = "" if ready else "That word was not prepared yet, so it was skipped"

    def midi_key(self, key, pressed):
        vocoder, count = self.vocoder, len(self.vocoder.words)
        if key == "space":  # try a word without a MIDI device
            if pressed - self.last_space > 0.15:
                note = vocoder.last_note
                vocoder.note(pressed, note, 100)
                threading.Timer(0.3, vocoder.note, (pressed + 0.3, note, 0)).start()
            self.last_space = pressed
            return
        at = min(vocoder.next, count - 1)
        if key == "left":
            vocoder.next = max(0, vocoder.next - 1)
        elif key == "right":
            vocoder.next = min(count, vocoder.next + 1)
        elif key == "home":
            vocoder.next = 0
        elif key in ("up", "down") and count:
            line, place = self.word_lines[at]
            if key == "down":
                later = [i for i in range(at, count) if self.word_lines[i][0] > line]
                vocoder.next = later[0] if later else count
            else:  # to the start of this line, or of the one before
                if vocoder.next < count and place == 0:
                    line = self.word_lines[max(0, at - 1)][0]
                vocoder.next = next(i for i in range(count) if self.word_lines[i][0] == line)
        else:
            return
        self.message = ""

    def start(self, key, pressed, index=None, gap=0):
        entry = self.renderer.ready.get(key)
        if entry is None:
            self.waiting = (key, pressed, index)
            self.message = "Preparing that line, it will play as soon as it is ready"
            return
        self.waiting = None
        self.message = ""
        if isinstance(key, tuple):
            del self.renderer.ready[key]
        elif entry.version != self.renderer.version:
            self.message = "That line still had the old settings; the new ones are on their way"
        if len(entry.audio):
            self.sound = self.player.play(entry, pressed, gap)
        else:
            self.player.stop()
            self.message = "Nothing to speak in that line"
            if self.reading:
                self.sound = object()  # nothing to wait for, so go straight on
                self._notify("done", self.sound, "")

    def read_next(self, pressed=None):
        """Read the next line of the file, after a gap unless a key asked for it."""
        if self.next >= len(self.lines):
            self.reading = self.pausing = False
            self.message = "End of file. Home goes back to the top, Up goes back one line"
            return
        index = self.next
        _, self.now, verse = self.lines[index]
        self.next += 1
        gap = 0 if pressed else self.args.gap / 1000 * (3 if verse else 1)
        self.start(self.now, pressed, index, gap)
        self.aim()

    def read_key(self, pressed):
        """The space bar in read mode: start, pause at the next sentence, or carry on."""
        self.message = ""
        if not self.reading:
            self.reading, self.pausing = True, False
            self.sound = self.player.resume() or self.sound
            if not self.player.current:
                self.read_next(pressed)
            elif self.sound is not self.player.current:  # something else was playing
                self.read_next(pressed)
        elif self.pausing:
            self.pausing, self.player.stop_at = False, None
        elif self.player.drop_queued() or self.waiting:  # between two lines already
            self.waiting = None
            self.next -= 1
            self.now = self.lines[self.next - 1][1] if self.next else ""
            self.reading = False
        else:
            self.pausing = True
            self.player.pause_at_sentence()

    def stop_reading(self):
        self.reading = self.pausing = False

    def speak_text(self, text, pressed):
        self.stop_reading()
        self.typed_count += 1
        self.now = text
        job = ("typed", self.typed_count)
        self.renderer.say(job, text)
        self.start(job, pressed)

    def settings_key(self, key, pressed):
        settings = self.settings
        if key in ("up", "down"):
            count = len(settings.rows())
            settings.at = (settings.at + (1 if key == "down" else -1)) % count
        elif key in ("left", "right"):
            old_device, old_latency = self.args.device, self.args.latency
            name = settings.change(1 if key == "right" else -1)
            self.message = ""
            if name in ("hold", "speed", "gap", "scream", "scream_all"):
                self.renderer.settings_changed()
            elif name == "latch":
                self.player.relatch(self.args.latch / 1000)
            elif name == "volume":
                self.player.volume = self.args.volume
            elif name == "voice":
                self.message = "Loading that voice. The old one works until it is ready"
                self.renderer.use_voice(settings.voice)
            elif name == "file":
                self.open_file()
            elif name in ("device", "latency"):
                self.reopen_sound(self.player.rate, old_device, old_latency)
        elif key == "enter":
            if self.now:
                self.speak_text(self.now, pressed)
        elif key == "space" and self.mode == "midi":
            self.midi_key(key, pressed)
        elif key == "space" and self.lines:
            self.file_key(key, pressed)
        elif len(key) == 1:
            settings.jump(key)

    def open_file(self):
        lines = []
        if self.settings.file:
            try:
                lines = read_lyrics(self.settings.file)
                if not lines:
                    self.message = "That file has no lyrics in it"
            except OSError as exc:
                self.message = f"Cannot read that file: {exc}"
        self.lines, self.next = lines, 0
        self.find_words()
        self.stop_reading()
        self.player.drop_queued()
        self.player.rest = None
        if self.waiting and self.waiting[2] is not None:
            self.waiting = None
        if not lines:
            if self.mode == "midi":
                self.midi_mode(False)
            self.mode = "type"
        self.renderer.use_lines(lines)

    def voice_loaded(self, model, error):
        if error:
            self.settings.voice = self.loaded
            self.message = error
            return
        self.loaded = model
        self.message = ""
        rate = self.renderer.singer.rate
        if rate != self.player.rate:
            self.reopen_sound(rate, self.args.device, self.args.latency)

    def reopen_sound(self, rate, old_device, old_latency):
        old_rate = self.player.rate
        self.player.close()
        try:
            self.player = Player(rate, self.args, self._notify)
        except Exception as exc:
            self.args.device, self.args.latency = old_device, old_latency
            self.player = Player(old_rate, self.args, self._notify)
            self.message = f"That sound output does not work: {exc}"
        if self.mode == "midi":
            self.player.vocoder = self.vocoder
            self.renderer.use_words(self.vocoder, self.player.rate)
        if self.reading and not self.waiting:  # that cut the line off, so read it again
            self.pausing = False
            self.next = max(0, self.next - 1)
            self.read_next()

    def on_key(self, key, pressed):
        letters = self.adjusting or not self.typing  # L, R and F are keys, not text
        if key == "quit":
            if pressed - self.last_quit < 2:
                return "quit"
            self.last_quit = pressed
            self.message = "Press Ctrl+C again to quit"
        elif key == "settings":
            self.adjusting = not self.adjusting
            self.message = ""
        elif key == "tab":
            if self.adjusting:
                self.adjusting = False
            elif self.lines:
                if self.reading and not self.pausing:
                    self.read_key(pressed)  # leaving read mode pauses it
                order = ["type", "line", "read", "midi"]
                self.message = ""
                if self.mode == "midi":
                    self.midi_mode(False)
                self.mode = order[(order.index(self.mode) + 1) % 4]
                if self.mode == "midi":
                    self.midi_mode(True)
            else:
                self.message = "No lyrics file yet. Choose one in the settings, Ctrl+P"
        elif key == "latch" or (key in "lL" and letters):
            if self.player.latch(self.args.latch / 1000):
                self.message = ""
            else:
                self.message = "Nothing has played yet, so there is nothing to latch"
        elif key == "release" or (key in "rR" and letters):
            self.player.release()
        elif key == "fade" or (key in "fF" and letters):
            self.player.fade(self.args.fade)
        elif key == "esc":
            self.waiting = None
            self.stop_reading()
            self.player.stop()
            self.player.release()
            self.vocoder.stop()
            self.message = "Stopped"
        elif self.adjusting:
            self.settings_key(key, pressed)
        elif self.typing:
            self.type_key(key, pressed)
        elif self.mode == "midi":
            self.midi_key(key, pressed)
        else:
            self.file_key(key, pressed)

    def type_key(self, key, pressed):
        if key == "enter":
            text, self.draft = self.draft.strip(), ""
            if text:
                if self.history[-1:] != [text]:
                    self.history.append(text)
                self.speak_text(text, pressed)
            self.recalled, self.unsent = len(self.history), ""
        elif key in ("up", "down"):
            self.recall(-1 if key == "up" else 1)
        elif key == "backspace":
            self.draft = self.draft[:-1]
        elif key == "space":
            self.draft += " "
        elif len(key) == 1:
            self.draft += key

    def recall(self, way):
        """Step through the phrases already spoken, like the history in a shell."""
        place = self.recalled + way
        if not 0 <= place <= len(self.history):
            return
        if self.recalled == len(self.history):
            self.unsent = self.draft
        self.recalled = place
        self.draft = self.history[place] if place < len(self.history) else self.unsent

    def file_key(self, key, pressed):
        if key == "space":
            held = pressed - self.last_space < REPEAT_GUARD
            self.last_space = pressed
            if held:
                return
            if self.mode == "read":
                self.read_key(pressed)
                return
            if self.next >= len(self.lines):
                self.message = "End of file. Home goes back to the top, Up goes back one line"
                return
            index = self.next
            self.next += 1
            self.now = self.lines[index][1]
            self.start(self.now, pressed, index)
        elif key == "up":
            self.next = max(0, self.next - 1)
        elif key == "down":
            self.next = min(len(self.lines), self.next + 1)
        elif key == "home":
            self.next = 0
        else:
            return
        if key != "space":
            self.player.rest = None  # you moved, so do not finish the paused line
            self.message = ""
        self.aim()

    def aim(self):
        # A line you are already waiting for comes before the ones after it.
        behind = self.waiting and self.waiting[2] is not None
        self.renderer.aim(self.waiting[2] if behind else self.next)

    def draw(self):
        width, height = shutil.get_terminal_size()
        width = max(20, width - 1)
        rows = []

        def add(label, text, style="", most=3):
            wrapped = textwrap.wrap(text, width - 8) or [""]
            for i, part in enumerate(wrapped[:most]):
                rows.append((f"{label if i == 0 else '':<8}{part}", style))

        if self.adjusting:
            rows.append((" SETTINGS   Letter or Up/Down = choose   Left/Right = change"
                         "   Ctrl+P = close",
                         "30;46"))
            rows.append((" Enter = hear the last text again   Space = "
                         + {"read": "pause/read", "midi": "next word"}.get(self.mode, "next line")
                         + "   L/R/F = latch/release/fade", "2"))
        elif self.typing:
            rows.append((" TYPE MODE   Enter = speak   Esc = stop"
                         + ("   Tab = line mode" if self.lines else "")
                         + ("   Up/Down = recall" if self.history else ""), "30;43"))
            rows.append((" Ctrl+L = latch   Ctrl+R = release   Ctrl+F = fade"
                         "   Ctrl+P = settings", "2"))
        elif self.mode == "midi":
            rows.append((" MIDI MODE   Each note = next word   Esc = stop   Tab = type mode",
                         "30;44"))
            rows.append((" Left/Right = word   Up/Down = line   Home = first word"
                         "   Space = try a word   Ctrl+P = settings", "2"))
        else:
            if self.mode == "line":
                rows.append((" LINE MODE   Space = next line   Esc = stop   Tab = read mode",
                             "30;42"))
            elif self.pausing:
                rows.append((" READ MODE   Pausing after this sentence   Space = keep going",
                             "30;45"))
            elif self.reading:
                rows.append((" READ MODE   Space = pause at the next sentence   Esc = stop",
                             "30;45"))
            else:
                rows.append((" READ MODE   PAUSED   Space = read on   Tab = MIDI mode",
                             "30;47"))
            rows.append((" L = latch   R = release   F = fade   Ctrl+P = settings"
                         "   Up/Down/Home",
                         "2"))
        if self.player.loop:
            ctrl = "Ctrl+" if self.typing and not self.adjusting else ""
            rows.append((" FADING OUT" if self.player.loop_left else
                         f" LATCHED    {ctrl}R = release   {ctrl}F = fade out", "37;41"))
        rows.append(("", ""))
        if self.mode == "midi":
            add("SUNG", self.sung, "1;36")
        else:
            add("NOW" if self.player.busy or self.waiting else "LAST", self.now, "1;36")
        rows.append(("", ""))
        if self.adjusting:
            top = self.renderer.singer.top
            for i, (name, label, value) in enumerate(self.settings.rows(top)):
                chosen = i == self.settings.at
                rows.append((f"  {'>' if chosen else ' '} {Settings.KEYS[name]}  "
                             f"{label:<19}{value}",
                             "1;33" if chosen else "0"))
            rows.append(("", ""))
        if self.mode == "midi":
            self.draw_words(add)
        elif self.adjusting and self.next < len(self.lines):
            add("NEXT", self.lines[self.next][1], "2", 1)
        elif self.next < len(self.lines):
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
        if self.typing and not self.adjusting:
            add("TYPE>", self.draft[-(width - 8) * 2:] + "_", "1")
            rows.append(("", ""))
        if self.message:
            add("", self.message, "1;31")
        if self.mode == "midi":
            info = f"words prepared {self.renderer.words_prepared()}/{len(self.vocoder.words)}"
            if self.midi and self.midi.names:
                info += "   listening to " + ", ".join(self.midi.names)
        else:
            info = f"prepared {self.renderer.prepared()}/{len(self.lines)}"
        if self.delay is not None:
            info += f"   last delay {self.delay:.0f} ms"
        if self.player.dropouts:
            info += f"   sound dropouts {self.player.dropouts}"
        add("", info, "2")
        text = "\r\n".join(f"\x1b[{style}m{row[:width]}\x1b[0m\x1b[K"
                           for row, style in rows[:height - 1])
        sys.stdout.write("\x1b[H" + text + "\x1b[J")
        sys.stdout.flush()


    def draw_words(self, add):
        at = self.vocoder.next
        if at >= len(self.vocoder.words):
            add("NEXT", "-- no words left --", "1;33")
            return
        line, place = self.word_lines[at]
        first = at - place
        words = self.vocoder.words[first: first + sum(1 for n, _ in self.word_lines
                                                      if n == line)]
        add("NEXT", self.vocoder.words[at], "1;33")
        add("", " ".join(f"[{w}]" if i == place else w for i, w in enumerate(words)), "0")
        if line + 1 < len(self.lines):
            add("", self.lines[line + 1][1], "2", 1)


# ---------------------------------------------------------------- start-up

CONFIG = """\
# Settings for sing.py, read when it starts.
# Leave a value empty to use the default. Lines that start with # are ignored.

# ---- What to perform ----

# The lyrics file. A plain name is looked for in this folder.
lyrics =
# The voice, by its name in the voices folder. Only needed if there is more than one.
voice =
# The mode to start in: type, line, read or midi
mode = type

# ---- MIDI ----

# Part of the name of the MIDI input to use, or all
midi = all
# The MIDI channel that sings, 1 to 16, or all
channel = all
# Start again after the last word: yes or no
loop = no

# ---- Sound ----

# How many times longer to hold vowels, 1 to 20. 1 is off
hold = 3
# 1 is normal, 0.5 half as fast. 0.1 to 4, but Piper cannot go much above 1.4
speed = 1
# Silence between sentences in read mode, in ms, 0 to 5000
gap = 300
# Strength of the scream for lines that start with !, 0 to 1
scream = 0.6
# Scream every line: yes or no
scream_all = no
# Length of the latched sound in ms, 30 to 5000
latch = 250
# How many repeats a latched sound takes to fade out, 1 to 50
fade = 5
# 0 to 1
volume = 0.9

# ---- Sound output ----

# Number or part of the name, from: sing.py --list-devices. Empty is the normal output
device =
# Sound buffer in ms, or low. Raise it (try 60) if the sound crackles
latency = low
"""


def read_config(path):
    """The settings in a config file, as text, under the names the options use."""
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",),
                                       comment_prefixes=("#", ";"))
    known = [line.split(" =")[0] for line in CONFIG.splitlines() if " =" in line
             and not line.startswith("#")]
    try:
        text = path.read_bytes().decode("utf-8-sig", "replace")
        parser.read_string("[settings]\n" + text, str(path))
    except OSError as exc:
        sys.exit(f"Cannot read the settings: {exc}")
    except configparser.DuplicateOptionError as exc:
        sys.exit(f"{path}: {exc.option} is in there twice")
    except configparser.Error as exc:
        bad = getattr(exc, "errors", None)
        where = f" near: {bad[0][1]}" if bad else ""
        sys.exit(f"{path}: every setting needs the form  name = value{where}")
    found = {}
    for name, value in parser["settings"].items():
        if name not in known:
            sys.exit(f"{path}: unknown setting {name!r}. The settings are: {', '.join(known)}")
        value = value.strip().strip('"')
        if not value:
            continue
        if name in ("loop", "scream_all"):
            if value.lower() not in ("yes", "no", "true", "false", "on", "off", "1", "0"):
                sys.exit(f"{path}: {name} must be yes or no, not {value!r}")
            value = value.lower() in ("yes", "true", "on", "1")
        elif name in ("midi", "channel") and value.lower() == "all":
            continue
        elif name in ("lyrics", "voice") and (path.resolve().parent / value).is_file():
            value = str(path.resolve().parent / value)
        found["file" if name == "lyrics" else name] = value
    return found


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


def save_wavs(folder, lines, singer, args):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, (_, text, _) in enumerate(lines, 1):
        path = folder / f"{i:03d}.wav"
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(singer.rate)
            audio, _ = singer.shape(text, singer.speak(text, args.speed), args)
            audio = audio * args.volume
            out.writeframes((audio * 32767).astype("<i2").tobytes())
        print(path, text)


def main():
    parser = argparse.ArgumentParser(description="Speak or sing lyrics live with Piper.")
    parser.add_argument("file", nargs="?", help="lyrics, one line per press of the space bar")
    parser.add_argument("--config", metavar="FILE",
                        help="settings file to use (default settings.ini next to sing.py)")
    parser.add_argument("--mode", choices=("type", "line", "read", "midi"), default="type",
                        help="the mode to start in (default type)")
    parser.add_argument("--voice", help="voice name in the voices folder, or path to a .onnx")
    parser.add_argument("--hold", type=float, default=3.0,
                        help="how many times longer to hold vowels (default 3, 1 = off)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="0.1 is a tenth as fast; above 1 Piper has a limit (0.1 to 4)")
    parser.add_argument("--gap", type=float, default=300, metavar="MS",
                        help="silence between sentences when reading on (default 300)")
    parser.add_argument("--scream", type=float, default=0.6, metavar="AMOUNT",
                        help="strength for lines that start with ! (0 to 1, default 0.6)")
    parser.add_argument("--scream-all", action=argparse.BooleanOptionalAction, default=False,
                        help="scream every line")
    parser.add_argument("--latch", type=float, default=250, metavar="MS",
                        help="length of the sound that L holds, in ms (default 250)")
    parser.add_argument("--fade", type=int, default=5, metavar="REPEATS",
                        help="how many repeats F takes to fade a held sound (default 5)")
    parser.add_argument("--volume", type=float, default=0.9, help="0 to 1 (default 0.9)")
    parser.add_argument("--device", help="sound output: number or part of its name")
    parser.add_argument("--latency", default="low",
                        help="sound buffer in ms; raise it (try 60) if the sound crackles")
    parser.add_argument("--midi", metavar="NAME",
                        help="MIDI input, or part of its name (default all of them)")
    parser.add_argument("--channel", type=int, default=0,
                        help="MIDI channel to sing, 1 to 16 (default 0, all of them)")
    parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=False,
                        help="in MIDI mode, start again after the last word")
    parser.add_argument("--list-devices", action="store_true",
                        help="show sound outputs and MIDI inputs")
    parser.add_argument("--save", metavar="FOLDER",
                        help="write one WAV per line to FOLDER instead of performing")
    parser.error = lambda text: sys.exit(f"Problem with a setting: {text}")
    args = parser.parse_args()
    config = Path(args.config) if args.config else HERE / "settings.ini"
    if not args.config and not config.exists():
        try:
            config.write_text(CONFIG, encoding="utf-8")
        except OSError:  # a folder that cannot be written to: the defaults will do
            pass
    if args.config or config.exists():
        parser.set_defaults(**read_config(config))
        args = parser.parse_args()  # again, so that options win over the file
    if args.mode not in ("type", "line", "read", "midi"):
        parser.error("the mode is type, line, read or midi")

    if args.list_devices:
        import sounddevice as sd
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_output_channels"]:
                print(f"{i:3}  {dev['name']}  ({sd.query_hostapis(dev['hostapi'])['name']})")
        print("MIDI inputs:", ", ".join(MidiInput.inputs()) or "none")
        return
    if not 1 <= args.hold <= 20 or not 0.1 <= args.speed <= 4 or not 0 <= args.volume <= 1:
        parser.error("use --hold 1 to 20, --speed 0.1 to 4, --volume 0 to 1")
    if not 30 <= args.latch <= 5000:
        parser.error("use --latch 30 to 5000")
    if not 0 <= args.gap <= 5000:
        parser.error("use --gap 0 to 5000")
    if not 0 <= args.channel <= 16:
        parser.error("use --channel 1 to 16, or 0 for all")
    if not 1 <= args.fade <= 50:
        parser.error("use --fade 1 to 50")
    if not 0 <= args.scream <= 1:
        parser.error("use --scream 0 to 1")
    if args.device and args.device.isdigit():
        args.device = int(args.device)
    if args.latency not in ("low", "high"):
        try:
            args.latency = float(args.latency)
            if not 1 <= args.latency <= 1000:
                raise ValueError
        except ValueError:
            parser.error("--latency is a number of milliseconds, 1 to 1000")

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
    singer = Singer(model)
    if args.save:
        save_wavs(args.save, lines, singer, args)
        return
    if not sys.stdin.isatty():
        sys.exit("Run this in a terminal window.")
    if os.name == "nt":
        os.system("")  # turns on colour codes in older Windows consoles
        sys.stdout.reconfigure(errors="replace")
    show = Show(lines, singer, args, model)
    before = show.settings.lines()
    show.run()
    changed = [line for line in show.settings.lines() if line not in before]
    if changed:
        print(f"You changed these settings. To keep them, put them in {config}:")
        print("\n".join(changed))


if __name__ == "__main__":
    main()
