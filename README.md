# Lyric singer

Speaks lyrics live with a Piper voice, holding the vowels so a pitch corrector can turn them into robot singing. It can also sing by itself, taking its notes from a MIDI sequencer or keyboard. Once set up, it needs no internet.

## The four modes

Tab goes from one to the next, and the coloured bar at the top shows which one you are in. The app starts in type mode, unless the [settings file](#the-settings-file) says otherwise.

1. **Type mode:** type text and press Enter to speak it.
2. **Line mode:** each press of Space speaks the next line of the file.
3. **Read mode:** Space starts reading the file, and it carries on by itself. Space again finishes the sentence and pauses. Space once more reads on from the next sentence.

4. **MIDI mode:** each MIDI note sings the next word of the file at that pitch. See [Singing from MIDI](#singing-from-midi).

The last three need a lyrics file. Line mode and read mode share the same place in it; MIDI mode keeps its own.

## Keys

| Key | Type mode | Line mode | Read mode |
| --- | --- | --- | --- |
| Space | types a space | speak the next line | read on, or pause at the next sentence |
| Enter | speak what you typed | nothing | nothing |
| Tab | line mode | read mode | MIDI mode, pausing at the next sentence |
| Ctrl+L | latch: keep the sound that just played going | same, or just L | same, or just L |
| Ctrl+R | release the latched sound at once | same, or just R | same, or just R |
| Ctrl+F | fade the latched sound out | same, or just F | same, or just F |
| Ctrl+P | open or close the settings | same | same |
| Esc | stop all sound, latched too | same | same |
| Up / Down | bring back phrases you typed earlier | move one line, silently | same |
| Home | nothing | go to the top, silently | same |
| Ctrl+C twice | quit | quit | quit |

To repeat a line, press Up, then Space. To repeat a typed phrase, press Up, then Enter.

In type mode, Up goes back through the phrases you have sent, and Down comes forward again to what you were typing. You can add to a phrase or shorten it before pressing Enter. The list lasts until you quit.

In read mode:

- A pause waits for the end of the sentence, even inside a line that holds several. If you change your mind before then, Space cancels it.
- A line without a full stop counts as one sentence.
- There are 300 ms between sentences and lines, and three times that after a blank line. Change it with **Gap in reading** in the settings.
- Esc stops at once. Space then goes on with the next line.
- Reading waits while a sound is latched.

## Singing from MIDI

Connect the sequencer by USB, start the app with a lyrics file, and press Tab until the bar says MIDI MODE. The bottom line shows which inputs it is listening to.

- **Note on** sings the next word at that note. **Note off** ends it. In between, the word's last vowel is held for as long as the note lasts.
- **A chord** sings one word in harmony. Notes that start within 30 ms of each other count as a chord.
- **Velocity** sets the loudness.
- Only note messages are used. Clock, start, stop and everything else is ignored, so starting a pattern again does not go back to the first word: press Home for that.
- **Two notes for one word:** put a hyphen in the lyrics. `tomb-stone` takes two notes.
- **Short notes:** a word always plays to its end, unless the next note cuts it off. At fast tempos, use short words or raise **Speed**.
- **Consonants come first.** In "street" the vowel arrives a little after the note does.
- **Low notes are the clearest.** In a test with 24 words, speech recognition understood 22 at G2, 20 at C3, 18 at G3, 14 at C4 and 10 at G4.

| Key | In MIDI mode |
| --- | --- |
| Left / Right | go back or on by one word, silently |
| Up / Down | go to the start of a line |
| Home | go to the first word |
| Space | sing the next word without a MIDI device, at the last note played |
| Esc | stop all sound, also a note that got stuck |

**If other tracks use up words,** such as a drum track, set `channel` to the one that should sing. After the last word the app stops; set `loop = yes` to start again instead. These go in the [settings file](#the-settings-file).

This voice is a vocoder: it is in tune by itself and does not need the pitch corrector. **Hold vowels** and the scream settings do not affect it. MIDI input works on Windows only, with nothing extra to install. Some MIDI devices can be used by only one program at a time, so close other music software if the app says an input is in use. If you plug the device in later, press Tab until you are back in MIDI mode.

## The settings file

The app reads `settings.ini`, next to `sing.py`, when it starts. It makes the file the first time you run it, with every setting explained and at its default. Edit it in Notepad, save, and start the app again. For example, to go straight into MIDI mode:

    lyrics = tombstone.txt
    mode = midi
    midi = all
    channel = 1
    loop = no

- **The mode to start in and the MIDI settings** are read only at the start. The lyrics file, voice and sound settings can also be changed while the app runs, see the next section.
- **Changes made while it runs are not saved.** When you quit, the app shows them, ready to paste into the file.
- **A mistake in the file** stops the app at the start, with a message that says what is wrong.
- **One file per song:** make copies and choose one with `sing.py --config song2.ini`.
- **Options win over the file**, such as `sing.py --channel 2`. `sing.py --help` lists them.
- Git ignores `settings.ini`, so updating the app leaves yours alone. Other `.ini` files are not ignored.

## Changing settings during the show

Press Ctrl+P. Press a setting's letter to jump to it, or use Up and Down. Left and Right change it, and it takes effect straight away. Ctrl+P closes the panel.

| Key | Setting | What it does | Option at start-up |
| --- | --- | --- | --- |
| H | Hold vowels | how many times longer vowels are held; 1 is off | `--hold 3` |
| S | Speed | 1 is normal, 0.5 half as fast, 0.1 a tenth as fast | `--speed 1` |
| G | Gap in reading | silence between sentences, 0 to 5000 ms | `--gap 300` |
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

**Speed limit:** Piper cannot make any sound shorter than a minimum, so above 1 it soon stops getting faster: at about 1.4 times with the small voice tested here. The panel shows your voice's limit when you pass it. Slower speeds are close to the number shown, but very short lines vary. The first time you move away from 1, the app measures the voice, which holds up new speech for a moment (1.7 seconds on a fast PC, longer on an old one). Do it before the show.

## What happens when

- **Blank lines** are never spoken. In line mode, one press always gives one line. The screen says "new verse" when the next line follows a blank.
- **End of file:** Space does nothing except show a message. It never wraps around to the top.
- **Space while a line is playing,** in line mode, cuts that line off and starts the next one at once.
- **Holding Space down, or bouncing it,** counts as one press. Presses less than 0.6 seconds apart are ignored.
- **Space before a line is ready:** it plays as soon as it is. Lines are prepared in the background from start-up. Wait for `prepared 40/40` (or however many lines you have) before the show.

## Screaming

Start a line with `!` to scream it, in the file or in type mode. The `!` is not spoken:

    I was built to sing for you
    !Turn me up and turn me round

This is an effect on the normal voice (growl, overdrive and hiss), not a recorded scream. More strength sounds rougher but gives the pitch corrector less to follow. If the corrector jumps around, lower the scream strength to 0.3.

## Latching a sound

Ctrl+L repeats the last 250 ms you heard until you end it. Outside type mode, plain L, R and F work too.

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
