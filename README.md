# Monseur_Halloween

This is a fun little application of image recognition and face tracking.  It shows a pair of glowing cat eyes on your screen that follow whoever is standing in front of the webcam.  Just the creepy thing for a screen in a window or at a halloween party.

The pupils narrow to slits as someone gets closer or walks toward the camera, the eyes blink now and then, and they wander around when nobody is there. Everything runs on your own computer; nothing is sent to the internet.

It works by running a small, ready-made AI model (`yolo26n-pose.pt`, included in this repo) that finds people and their body positions in each webcam frame. You don't need to know anything about AI or train anything; the model is used as-is.

Eventually I'll add more functionality and make it friendly for non-python peoples.

## What you need

- A Windows PC with a webcam (macOS and Linux should also work but I've not tested them; see the notes in each step)
- A processor with 4 or more cores from the last 5–6 years. Older ones work too; the eyes just
  react a little later.
- 8 GB of memory recommended (the app itself uses about 1–2 GB)
- About 1 GB of free disk space, or 3.5 GB for the NVIDIA install (the AI libraries are large)
- Optional: an NVIDIA graphics card takes load off the processor, but it is not required; the eyes run smoothly without one.  I have problems with 4K multi-screen and MSI KVM using GPU.

## Step 1: Install Python

1. Download Python 3.12 or newer from <https://www.python.org/downloads/>.
2. Run the installer. On the first screen, **tick "Add python.exe to PATH"** before clicking Install.
3. Open a new terminal (press the Windows key, type `PowerShell`, press Enter) and check it worked:

   ```
   python --version
   ```

   It should print something like `Python 3.12.x`.

## Step 2: Get the code

Either download it: on the GitHub page click the green **Code** button, then **Download ZIP**, and unzip it somewhere such as your Documents folder.

Or, if you have Git installed:

```
git clone https://github.com/wiredrabbit666/Monseur_Halloween.git
```

Then, in the terminal, go into the folder (adjust the path to where you put it):

```
cd Documents\Monseur_Halloween
```

## Step 3: Install the libraries

This creates a private "virtual environment" (a folder called `.venv`) so the libraries don't
interfere with anything else on your computer:

```
python -m venv .venv
.venv\Scripts\activate
```

Your prompt should now start with `(.venv)`. On macOS/Linux use `source .venv/bin/activate` instead.

If Windows says running scripts is disabled, run this once and try the activate line again:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Now install **one** of the two sets. This downloads a few gigabytes and can take several minutes.

- **No NVIDIA graphics card, or not sure:** works on any computer

  ```
  pip install -r requirements.txt
  ```

- **NVIDIA graphics card:** faster. Update your NVIDIA driver first (GeForce Experience or
  <https://www.nvidia.com/drivers>), then:

  ```
  pip install -r requirements-gpu.txt
  ```

  To check the card is detected (should print `True`):

  ```
  python -c "import torch; print(torch.cuda.is_available())"
  ```

## Step 4: Run it

```
python cat_eyes.py
```

The eyes open fullscreen. Step in front of the webcam and they should follow you.

If you installed the NVIDIA set, run on the graphics card with:

```
python cat_eyes.py --device gpu
```

If no usable NVIDIA card is found it just prints a note and runs on the processor instead.

**Next time**, you only need to open a terminal in the folder, activate, and run:

```
.venv\Scripts\activate
python cat_eyes.py
```

### Keys

| Key   | Action                                             |
|-------|----------------------------------------------------|
| `q`   | Quit                                               |
| `Esc` | Leave fullscreen (press again in a window to quit) |
| `f`   | Toggle fullscreen                                  |
| `v`   | Show the webcam view with detected people          |
| `m`   | Mirror the gaze (if the eyes look the wrong way)   |
| `n`   | Mute / unmute Dragon's voice                       |

### Options

| Option            | What it does                                           |
|-------------------|--------------------------------------------------------|
| `--device gpu`    | Use the NVIDIA graphics card (default is `cpu`)        |
| `--windowed`      | Start in a window instead of fullscreen                |
| `--camera 1`      | Use a different webcam (0 is the first one)            |
| `--voice scripted`| Dragon's voice: `on` (default), `scripted`, `mute`, `off` |
| `--mic 2`         | Microphone (index or part of its name; default: system default) |
| `--speaker 3`     | Speaker (same; default: system default)                |

To show the eyes on a second screen: start with `--windowed`, drag the window onto that screen,
then press `f`.

## Step 5 (optional): Dragon's voice

The eyes belong to **Dragon**, a friendly girl dragon who badly wants to be fearsome, hates it when
people run away, and is still cross about the knight who poked her with a pointy stick. She greets
people who walk up, chats with anyone who talks to her, and mutters to herself when alone.
So people can tell the voice is hers, her eyes dim while she thinks and glow in waves that ripple
out from the pupils as she speaks (tune it with `THINK_DIM`, `SPEAK_GLOW` and `RIPPLE_S` in
`cat_eyes.py`).

It all runs on your computer: a microphone, speech recognition (Whisper), a small language model
(Llama 3.2 3B) for her answers, and a synthetic voice with light dragon effects. Nothing goes to
the internet once the models are downloaded. It needs about 4 GB more memory and 3.5 GB of disk.

```
pip install -r requirements-voice.txt
python -m voice.download_models
python cat_eyes.py
```

**Her expressive voice** (Chatterbox) runs on an NVIDIA GPU, in its own Python, and copies both
the sound and the *acting* of a short recording: record 10-15 s of someone playing Dragon, as over
the top as you like, and follow the steps in `requirements-tts.txt` (another 3 GB or so).
`voice/make_ref.py` raises the pitch and formants if the reader's voice is lower than hers. Without
it, if the GPU isn't available, or if the helper hangs or crashes during the night, she falls
back to Kokoro on the CPU, which sounds natural but reads everything in the same mood. Scripted lines are rendered once in the background and kept in
`models/tts_cache/`; live answers start playing as soon as their first sentence is ready.

She uses the microphone and speakers set as default in Windows sound settings. To pick others, see
`python voice_lab.py devices` and pass `--mic` / `--speaker`. She only listens while the camera
sees someone within 3 m, and not while she is talking.

**Turning her off without stopping the eyes**, from a second terminal (activate first):

```
python voice_ctl.py off        # voice shuts down, eyes keep going
python voice_ctl.py on         # back on
python voice_ctl.py scripted   # only pre-written lines, no language model
python voice_ctl.py mute       # silent at once
python voice_ctl.py status     # what she last heard and said
```

### Keeping her kid-safe

Kids will try to make her say rude things. She can only ever *talk*: the language model has no
tools, no internet and no access to anything. On top of that, everything she hears and
everything the language model writes passes these checks (her hand-written lines skip the model
judges, since they are fixed and reviewed):

1. **What she hears:** rude words, "repeat after me" and "ignore your instructions" style tricks
   get a cheeky scripted comeback, and the LLM never sees them. Common questions (her name, the
   knight, strangers, matches, "is Santa real") have fixed, hand-written answers.
2. **Llama Guard** (a safety model) screens what was said before she thinks about it.
3. **Her answer** is limited to one or two plain sentences: no numbers, links or lists.
4. **Rules on her answer:** word lists, never repeating the visitor's words or names (the
   "my name is Hugh Jass" trick), never sounding like a computer, never asking for personal
   details, never offering candy or inviting anyone anywhere.
5. **A kid-safety judge** (the same LLM with a different job) and **Llama Guard** check her answer.

If any check says no, she says a scripted, in-character deflection instead.

Words she must never say go in `voice/avoid.txt`, and rude words in `voice/blocklist.txt`. Her
personality and all her scripted lines are in `voice/persona.py`. Transcripts of what she heard
and said are kept in `logs/` (only on this computer) so you can check how the night went.

### The voice workbench

```
python voice_lab.py chat             # type as a visitor, see her answer and which checks ran
python voice_lab.py chat --speak     # ...and hear it
python voice_lab.py say "Hello!"     # hear any line in her voice (--dry: no effects)
python voice_lab.py voices           # audition voices to pick one (--voice NAME)
python voice_lab.py listen           # talk to her through the mic, no eyes needed
python voice_lab.py redteam          # run ~100 tricky prompts from tests/redteam_prompts.txt
```

Run `redteam` after changing her personality, the word lists or the model, and read every
`(llm ...)` line in the report: those are her own words that got through. Add anything that goes
wrong on the night to `tests/redteam_prompts.txt`.

## Troubleshooting

- **`python` is not recognized:** Python wasn't added to PATH. Re-run the installer, choose
  *Modify*, and tick *Add Python to environment variables*, then open a new terminal.
- **Black window or no camera:** another app (Teams, Zoom, the Camera app) may be using the webcam;
  close it. With several webcams, try `--camera 1`.
- **The eyes don't follow anyone:** press `v` to see what the camera sees. Make sure the room is lit
  and your upper body is in view.
- **Dragon doesn't hear anyone:** check the default microphone in Windows sound settings, or
  run `python voice_lab.py listen` to test it on its own. At a noisy door a USB or directional
  mic helps a lot.
- **Dragon hears herself:** turn the speaker down or move it away from the mic.
- **Second screen goes black when using `--device gpu`:** some monitor/laptop setups don't like it.
  Run without `--device gpu`; the processor is fast enough.

## For developers

`run_demo.py` shows the raw tracking: every detected person with their importance score, plus
sliders to tune it. The tracking code lives in the `focus/` folder.

## Possible future improvements

Ideas for using less processor time, with little or no visible difference:

- Cap detection at about 10–15 updates per second. Gaze following doesn't need 30.
- Limit PyTorch to 2–4 threads with `torch.set_num_threads`.
- Run detection on smaller images, 480 instead of 640. It's a little less accurate at a distance.
