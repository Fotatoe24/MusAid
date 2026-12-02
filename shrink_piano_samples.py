"""
Shrink piano note samples for the web app.

The original piano recordings are 8-74 s long stereo WAVs (427 MB in
total) and start with up to 0.7 s of silence. The result page plays a
sample from the start each time a note is clicked, so only the first
few seconds are ever heard.

For each WAV in SOURCE this writes a copy to DEST that:
  - starts just before the note begins (leading silence removed),
  - keeps KEEP_SECONDS seconds and fades out smoothly,
  - is mono 16-bit PCM at the original sample rate.

Usage:
    python shrink_piano_samples.py <source_folder> <dest_folder>

Example:
    python shrink_piano_samples.py ..\\MusAid_audio_originals\\piano static\\audio\\piano
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf


KEEP_SECONDS = 4.0
FADE_OUT_SECONDS = 0.6
FADE_IN_SECONDS = 0.005
PRE_ROLL_SECONDS = 0.02
ONSET_THRESHOLD = 0.01  # fraction of the file's peak level


def shrink(source_file, dest_file):

    audio, sample_rate = sf.read(
        source_file,
        dtype="float32",
        always_2d=True
    )

    mono = audio.mean(axis=1)

    level = np.abs(mono)
    peak = float(level.max())

    if peak <= 0:
        start = 0
    else:
        onset = int(np.argmax(level > peak * ONSET_THRESHOLD))
        start = max(0, onset - int(PRE_ROLL_SECONDS * sample_rate))

    end = min(len(mono), start + int(KEEP_SECONDS * sample_rate))
    clip = mono[start:end].copy()

    fade_in = min(len(clip), int(FADE_IN_SECONDS * sample_rate))
    if fade_in > 0:
        clip[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)

    fade_out = min(len(clip), int(FADE_OUT_SECONDS * sample_rate))
    if fade_out > 0:
        # Cosine fade sounds smoother than a straight line.
        curve = 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade_out)))
        clip[-fade_out:] *= curve.astype(np.float32)

    sf.write(
        dest_file,
        np.clip(clip, -1.0, 1.0),
        sample_rate,
        subtype="PCM_16"
    )

    return len(mono) / sample_rate, len(clip) / sample_rate


def main():

    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    source = Path(sys.argv[1])
    dest = Path(sys.argv[2])

    if source.resolve() == dest.resolve():
        print("Source and destination must be different folders.")
        sys.exit(1)

    dest.mkdir(parents=True, exist_ok=True)

    files = sorted(source.glob("*.wav"))

    if not files:
        print("No .wav files found in", source)
        sys.exit(1)

    for source_file in files:
        before, after = shrink(source_file, dest / source_file.name)
        print(f"{source_file.name}: {before:.1f}s -> {after:.1f}s")

    print(f"\nDone: {len(files)} files written to {dest}")


if __name__ == "__main__":
    main()
