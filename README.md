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

1. `symbol_detection.py`: runs the YOLO model (`models/best.pt`) and
   cleans up duplicate detections.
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

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Flask app: routes, recognition pipeline, annotation drawing |
| `templates/` | Pages: `index.html` (home/upload), `result.html`, `loading.html` |
| `static/css/style.css` | Home page styles |
| `static/audio/` | Note samples for piano, violin and guitar |
| `models/best.pt` | Trained YOLO model |
| `convert_*.py`, `download_piano.py` | One-off tools used to build the audio samples |
| `uploads/`, `outputs/` | Uploaded images and results (created automatically, not in git) |
