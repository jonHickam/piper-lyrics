# Lyric singer

Speaks lyrics live with a Piper voice, holding the vowels so a pitch corrector can turn them into robot singing. Once set up, it needs no internet.

## Keys

It starts in **type mode**. Once a lyrics file is chosen, Tab switches to **file mode** and back. The coloured bar at the top shows which mode you are in, with the keys under it.

| Key | Type mode | File mode |
| --- | --- | --- |
| Enter | speak what you typed | nothing |
| Space | types a space | speak the next line |
| Tab | go to the lyrics file | go back to typing |
| Ctrl+L | latch: keep the sound that just played going | same, or just L |
| Ctrl+R | release the latched sound at once | same, or just R |
| Ctrl+F | fade the latched sound out | same, or just F |
| Ctrl+P | open or close the settings | same |
| Esc | stop all sound, latched too | same |
| Up / Down | nothing | move back or forward one line, silently |
| Home | nothing | go to the top, silently |
| Ctrl+C twice | quit | quit |

Switching modes keeps your place in the file and anything you have typed. To repeat a line in file mode, press Up, then Space.

## Changing settings during the show

Press Ctrl+P. Press a setting's letter to jump to it, or use Up and Down. Left and Right change it, and it takes effect straight away. Ctrl+P closes the panel.

| Key | Setting | What it does | Option at start-up |
| --- | --- | --- | --- |
| H | Hold vowels | how many times longer vowels are held; 1 is off | `--hold 3` |
| S | Speed | 1 is normal, 0.5 half as fast, 0.1 a tenth as fast | `--speed 1` |
| C | Scream strength | for lines that start with `!`, 0 to 1 | `--scream 0.6` |
| E | Scream every line | yes or no | `--scream-all` |
| T | Latch length | length of the latched sound, 30 to 5000 ms | `--latch 250` |
| D | Fade length | how many repeats a fade takes, 1 to 50 | `--fade 5` |
| V | Volume | 0 to 100 % | `--volume 0.9` (0 to 1) |
| O | Voice | any voice in the `voices` folder | `--voice NAME` |
| Y | Lyrics file | any `.txt` file in this folder, or none | the file's name |
| U | Sound output | where the sound goes | `--device 8` |
| B | Sound buffer | raise it if the sound crackles or the screen reports dropouts | `--latency 60` |

- In the panel, Enter speaks the last text again so you can hear the change. Space, L, R and F also work.
- After a change, lines are prepared again in the background. Until a line is ready, Space plays it with the old settings instead of making you wait.
- Changing the voice, sound output or buffer can interrupt the sound. Do that between songs.
- When you quit, the app prints the options that start it with the same settings.

**Speed limit:** Piper cannot make any sound shorter than a minimum, so above 1 it soon stops getting faster: at about 1.4 times with the small voice tested here. The panel shows your voice's limit when you pass it. Slower speeds are close to the number shown, but very short lines vary. The first time you move away from 1, the app measures the voice, which holds up new speech for a moment (1.7 seconds on a fast PC, longer on an old one). Do it before the show.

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

This is an effect on the normal voice (growl, overdrive and hiss), not a recorded scream. More strength sounds rougher but gives the pitch corrector less to follow. If the corrector jumps around, lower the scream strength to 0.3.

## Latching a sound

Ctrl+L repeats the last 250 ms you heard until you end it. In file mode and in the settings, plain L, R and F work too.

- **Release (R)** ends it at once. **Fade (F)** lets it die away over 5 more repeats. Change both lengths in the settings.
- **During a line:** the line waits while the sound is held, and carries on after the release or fade.
- **After a line:** the end of the line is held, and release or fade ends in silence.
- **A new line while latched** sings over the held sound, and drops the rest of a waiting line. A pitch corrector that follows one voice may get confused by two at once.
- L does nothing while a sound is already latched, so holding the key down is safe.

For a smooth held note, latch during a vowel. Short lengths sound like a buzz, long ones like a repeating stutter.

## Set up the laptop

You need the internet for this part only.

1. Install 64-bit **Python 3.13** from python.org. Versions 3.11 to 3.14 also work. Newer ones do not yet, because onnxruntime (a package Piper needs) has no version for them. It can sit alongside another Python.
2. Copy this folder to the laptop and open a terminal in it.
3. Create the environment and install the packages:

   Windows:

       py -3.13 -m venv --clear venv
       venv\Scripts\python -m pip install piper-tts sounddevice

   Mac or Linux (on Linux, first install `libportaudio2` with your package manager):

       python3 -m venv venv
       venv/bin/python -m pip install piper-tts sounddevice

   If this ends with `ResolutionImpossible` and names `onnxruntime`, the environment has the wrong Python. Check it with `venv\Scripts\python --version`, then repeat this step with Python 3.13.

4. Add a voice. See [Get a voice](#get-a-voice).
5. Turn off Wi-Fi and do a full run-through, to prove it works offline.

Limits to check first: 32-bit Windows will not work, because Piper has no package for it. Windows 7 is too old for the Python version Piper needs. The newest onnxruntime has no Intel Mac version, so on an Intel Mac use Python 3.11 so that pip can pick an older one; this is untested.

## Get a voice

A voice is two files that must sit together in the `voices` folder: `NAME.onnx` (the voice, usually about 60 MB) and `NAME.onnx.json` (its settings). Neither is included in this repository.

### From the main Piper collection

1. Listen to the [samples](https://rhasspy.github.io/piper-samples) and note the voice's full name, such as `en_US-joe-medium`.
2. In this folder, download it:

   Windows:

       venv\Scripts\python -m piper_tts.download_voices en_US-joe-medium --data-dir voices

   Mac or Linux:

       venv/bin/python -m piper_tts.download_voices en_US-joe-medium --data-dir voices

To list every voice name, run the same command without a name: `venv\Scripts\python -m piper_tts.download_voices`

### From someone else's page on Hugging Face

1. Search [Hugging Face](https://huggingface.co/models?search=piper) and open a voice's page. It must be a Piper voice with a `.onnx` file; `.ckpt`, `.pt` and `.gguf` files will not work here.
2. Open the **Files and versions** tab and use the download arrow beside the `.onnx` file and its `.json` file.
3. Move both into the `voices` folder.
4. Check the names. The settings file must have the voice file's full name plus `.json`: `robot.onnx` goes with `robot.onnx.json`. If it is called `config.json` or `robot.json`, rename it. Windows may hide file endings; in File Explorer turn on **View > File name extensions**.

Anyone can upload there, so read the page and licence, and prefer voices with a clear author.

### Use it

With one voice in the folder, the app finds it by itself. With several, choose in the settings, or name one at start-up without `.onnx`:

    venv\Scripts\python sing.py sample_lyrics.txt --voice en_US-joe-medium

On an old laptop, `medium`, `low` and `x_low` voices respond faster to typed text than `high` ones. Check the [licence](#voice-licences) before performing in public.

## Run it

Windows (on Mac or Linux use `venv/bin/python`):

    venv\Scripts\python sing.py sample_lyrics.txt

The file is optional: you can choose one later in the settings. All the settings above can also be given as options here. There are two more:

| Option | What it does |
| --- | --- |
| `--list-devices` | list the sound outputs, for `--device` |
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
