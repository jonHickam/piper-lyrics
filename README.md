# Lyric singer

Speaks lyrics live with a Piper voice, holding the vowels so a pitch corrector can turn them into robot singing. Once set up, it needs no internet.

## Keys

It starts in **file mode**. The coloured bar at the top always shows which mode you are in.

| Key | File mode | Type mode |
| --- | --- | --- |
| Space | speak the next line | types a space |
| Tab | go to type mode | go back to the file, keeping your place and what you typed |
| Enter | nothing | speak what you typed |
| L (Ctrl+L in type mode) | latch: keep the sound that just played going | types an L; use Ctrl+L |
| R (Ctrl+R in type mode) | release the latched sound | types an R; use Ctrl+R |
| Esc | stop all sound, latched too | stop all sound, latched too |
| Up / Down | move back or forward one line, silently | nothing |
| Home | go to the top, silently | nothing |
| Ctrl+C twice | quit | quit |

To repeat a line, press Up, then Space.

## What happens when

- **Blank lines** are skipped, so one press always gives one sung line. The screen says "new verse" when the next line follows a blank.
- **End of file:** Space does nothing except show a message. It never wraps around to the top.
- **Space while a line is playing** cuts that line off and starts the next one at once.
- **Holding Space down, or bouncing it,** counts as one press. Presses less than 0.6 seconds apart are ignored.
- **Space before a line is ready:** it plays as soon as it is. Lines are prepared in the background from start-up. Wait for `prepared 40/40` (or however many lines you have) before the show.

## Screaming

Start a line with `!` to scream it, in the file or in type mode. The `!` is not spoken:

    I was built to sing for you
    !Turn me up and turn me round

This is an effect on the normal voice (growl, overdrive and hiss), not a recorded scream. More strength sounds rougher but gives the pitch corrector less to follow. If the corrector jumps around, try `--scream 0.3`.

## Latching a sound

Press L and the last 250 ms you heard repeats until you press R. The screen shows a red LATCHED bar.

- **During a line:** the line waits while the sound is held. R carries on from where it stopped.
- **After a line:** L holds the end of it. R gives silence.
- **Space while latched** sings the next line over the held sound, and drops the rest of a waiting line. A pitch corrector that follows one voice may get confused by two at once, so release first if you use one.
- L does nothing while a sound is already latched, so holding the key down is safe.

Change the length with `--latch 400` (in ms, 30 to 5000). For a smooth held note, press L during a vowel. Short lengths sound like a buzz, long ones like a repeating stutter.

## Set up the laptop

You need the internet for this part only.

1. Install 64-bit Python from python.org. Version 3.11 is a good choice for an old machine. On Windows, tick "Add Python to PATH".
2. Copy this folder to the laptop and open a terminal in it.
3. Create the environment and install the packages:

   Windows:

       python -m venv venv
       venv\Scripts\python -m pip install piper-tts sounddevice

   Mac or Linux (on Linux, first install `libportaudio2` with your package manager):

       python3 -m venv venv
       venv/bin/python -m pip install piper-tts sounddevice

4. Put your voice in the `voices` folder. A voice is two files: `NAME.onnx` and `NAME.onnx.json`.
5. Turn off Wi-Fi and do a full run-through, to prove it works offline.

Limits to check first: 32-bit Windows will not work, because Piper has no package for it. Windows 7 is too old for the Python version Piper needs. The newest onnxruntime (a package Piper needs) has no Intel Mac version, so on an Intel Mac use Python 3.11 so that pip can pick an older one; this is untested.

## Run it

Windows (on Mac or Linux use `venv/bin/python`):

    venv\Scripts\python sing.py sample_lyrics.txt

With no file, it starts in type mode. With several voices in the folder, add `--voice NAME`.

| Option | What it does |
| --- | --- |
| `--hold 5` | hold vowels 5 times longer. Default 3; 1 is normal speech |
| `--slow 1.3` | slow everything down, consonants included |
| `--scream 0.8` | strength of lines that start with `!`, from 0 to 1. Default 0.6 |
| `--scream-all` | scream every line |
| `--latch 400` | length of the latched sound in ms. Default 250 |
| `--list-devices` | list the sound outputs |
| `--device 8` | use that output, by number or part of its name |
| `--latency 60` | bigger sound buffer, in ms. Try it if the sound crackles or the screen reports dropouts |
| `--save FOLDER` | write one WAV per line instead of performing |

## Getting to the pitch corrector

- **Hardware box:** connect the laptop's output to it. Use `--device` to pick an audio interface.
- **Plugin on the laptop:** send the sound to a virtual audio cable with `--device`, and use the cable as the plugin host's input.
- **In advance:** use `--save` and tune the WAVs in your audio software. This app does not play the tuned files back.

The app keeps the voice's natural pitch movement and leaves the tuning to the corrector. Set the corrector to its fastest retune speed for the most robotic sound.

## Delay

The screen shows the delay of the last press, so you can check it on the laptop. It includes what the sound driver reports, but not the pitch corrector or speakers. Prepared lines do not depend on the laptop's speed. Typed text does, because it is made after you press Enter. For less typing delay, choose an `x_low` or `low` quality voice.

## Voice licences

Check the voice's licence before performing in public. For example, Piper's `lessac` voice comes from recordings licensed for research only. Piper lists voices that allow commercial use in `docs/COMMERCIAL_USE.md` at github.com/OHF-Voice/piper1-gpl.

## Licence

Copyright (C) 2026 jonHickam. This app is free software under the GNU General Public License, version 3 or later; see [LICENSE](LICENSE). It uses Piper, which has the same licence. Voices have their own licences.
