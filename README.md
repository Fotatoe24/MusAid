# MusAid

MusAid reads sheet music from an image. A YOLO model finds the musical
symbols, the app works out the pitch of every note, labels them on the
sheet, and lets you hear each note on piano, violin or classical guitar.

## Setup

Requires Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Then open **https://127.0.0.1:8000**. The dev server uses a temporary
self-signed certificate, so the browser shows a warning: choose
*Advanced → Proceed*.

## How it works

1. `symbol_detection.py`: runs the YOLO model the user picked (see
   "Recognition models" below) and cleans up duplicate detections.
2. `staff_grouping.py`: assigns each symbol to its staff.
3. `pitch_recognition.py`: finds the five staff lines and the pitch of
   each note.
4. `app.py`: removes false notes (rests, specks, time signatures,
   duplicates).
5. `key_signature.py`: applies the key signature.
6. `written_accidentals.py`: applies sharps, flats and naturals written
   next to notes.
7. `app.py`: draws the note names on the sheet and saves the result as
   JSON for the result page.

## Recognition models

The home page lets the user pick one of three YOLOv8n models, all trained
for 80 epochs on the same 136 classes. Put each weight file in `models/`
under this exact name:

| Option | File | Trained on |
|---|---|---|
| Printed (default) | `models/A_printed_best.pt` | Printed sheet music |
| Handwritten | `models/B_handwritten_best.pt` | Handwritten sheet music |
| Unified | `models/C_unified_best.pt` | Printed and handwritten together |

Only the models whose file is present are offered. If none of the three
is there, the app falls back to the original `models/best.pt`. Each
model is loaded the first time it is used. `/model-status` shows which
files were found and which are loaded.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Flask app: routes, recognition pipeline, annotation drawing |
| `templates/` | Pages: `index.html` (home/upload), `result.html`, `loading.html` |
| `static/css/style.css` | Home page styles |
| `static/audio/` | Note samples for piano, violin and guitar |
| `models/*.pt` | Trained YOLO models (see below) |
| `convert_*.py`, `download_piano.py` | One-off tools used to build the audio samples |
| `uploads/`, `outputs/` | Uploaded images and results (created automatically, not in git) |
