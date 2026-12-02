from pathlib import Path
import re

import numpy as np
import soundfile as sf


# =========================================================
# PATHS
# =========================================================

SOURCE_FOLDER = Path(
    r"C:\Users\trini\OneDrive\Documents\1644stereo"
)

OUTPUT_FOLDER = Path(
    r"C:\Users\trini\OneDrive\Documents\MusAid\static\audio\guitar"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# NOTE UTILITIES
# =========================================================

NOTE_TO_SEMITONE = {
    "C": 0,
    "Db": 1,
    "D": 2,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "Gb": 6,
    "G": 7,
    "Ab": 8,
    "A": 9,
    "Bb": 10,
    "B": 11
}

SEMITONE_TO_NOTE = [
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B"
]


def pitch_to_midi(
    pitch
):

    match = re.fullmatch(
        r"([A-G](?:b)?)(\d+)",
        pitch
    )

    if not match:

        raise ValueError(
            f"Invalid pitch: {pitch}"
        )

    note_name = (
        match.group(1)
    )

    octave = int(
        match.group(2)
    )

    return (
        (octave + 1) * 12
        +
        NOTE_TO_SEMITONE[
            note_name
        ]
    )


def midi_to_pitch(
    midi
):

    octave = (
        midi // 12
        -
        1
    )

    note_name = (
        SEMITONE_TO_NOTE[
            midi % 12
        ]
    )

    return (
        f"{note_name}{octave}"
    )


def build_pitch_range(
    start_pitch,
    end_pitch
):

    start_midi = (
        pitch_to_midi(
            start_pitch
        )
    )

    end_midi = (
        pitch_to_midi(
            end_pitch
        )
    )

    return [
        midi_to_pitch(
            midi
        )
        for midi
        in range(
            start_midi,
            end_midi + 1
        )
    ]


# =========================================================
# AUDIO ONSET DETECTION
# =========================================================

def detect_note_onsets(
    audio,
    sample_rate,
    expected_count
):

    # Convert stereo → mono for analysis only.
    if audio.ndim > 1:

        mono = np.mean(
            audio,
            axis=1
        )

    else:

        mono = audio.copy()


    mono = np.abs(
        mono.astype(
            np.float64
        )
    )


    # -----------------------------------------------------
    # RMS envelope
    # -----------------------------------------------------

    frame_size = 2048
    hop_size = 256

    if len(mono) < frame_size:

        return [
            0
        ]


    rms_values = []

    for start in range(
        0,
        len(mono) - frame_size,
        hop_size
    ):

        frame = mono[
            start:
            start + frame_size
        ]

        rms = np.sqrt(
            np.mean(
                frame * frame
            )
        )

        rms_values.append(
            rms
        )


    rms_values = np.asarray(
        rms_values
    )


    if len(rms_values) == 0:

        return [
            0
        ]


    # -----------------------------------------------------
    # Smooth the envelope
    # -----------------------------------------------------

    smooth_size = 5

    kernel = (
        np.ones(
            smooth_size
        )
        /
        smooth_size
    )

    smooth_rms = np.convolve(
        rms_values,
        kernel,
        mode="same"
    )


    # -----------------------------------------------------
    # Detect strong positive attacks
    # -----------------------------------------------------

    difference = np.diff(
        smooth_rms,
        prepend=smooth_rms[0]
    )


    maximum_difference = (
        np.max(
            difference
        )
    )

    if maximum_difference <= 0:

        return [
            0
        ]


    # Candidate attacks must have a noticeable rise.
    threshold = (
        maximum_difference
        *
        0.10
    )


    candidates = []


    # Guitar notes in these scale recordings should not
    # occur extremely close together.
    minimum_gap_seconds = 0.28

    minimum_gap_frames = int(
        minimum_gap_seconds
        *
        sample_rate
        /
        hop_size
    )


    for index in range(
        1,
        len(difference) - 1
    ):

        if (
            difference[index]
            > threshold
            and
            difference[index]
            >= difference[index - 1]
            and
            difference[index]
            >= difference[index + 1]
        ):

            candidates.append(
                index
            )


    # -----------------------------------------------------
    # Remove candidates too close to each other
    # -----------------------------------------------------

    filtered = []

    for candidate in candidates:

        if not filtered:

            filtered.append(
                candidate
            )

            continue


        if (
            candidate
            -
            filtered[-1]
            >=
            minimum_gap_frames
        ):

            filtered.append(
                candidate
            )

        elif (
            difference[candidate]
            >
            difference[
                filtered[-1]
            ]
        ):

            filtered[-1] = (
                candidate
            )


    # -----------------------------------------------------
    # If we found too many attacks, keep strongest ones.
    # -----------------------------------------------------

    if (
        len(filtered)
        >
        expected_count
    ):

        strongest = sorted(
            filtered,
            key=lambda index:
                difference[index],
            reverse=True
        )[
            :expected_count
        ]

        filtered = sorted(
            strongest
        )


    # -----------------------------------------------------
    # Fallback:
    # If automatic onset detection doesn't find enough,
    # estimate the positions evenly.
    # -----------------------------------------------------

    if (
        len(filtered)
        !=
        expected_count
    ):

        print(
            "      ⚠️ Onset detector found "
            f"{len(filtered)}, expected "
            f"{expected_count}."
        )

        print(
            "      ↳ Using timing-assisted fallback."
        )


        duration_seconds = (
            len(audio)
            /
            sample_rate
        )


        # Avoid the final tiny section after the last note.
        estimated_spacing = (
            duration_seconds
            /
            expected_count
        )


        filtered = []

        for index in range(
            expected_count
        ):

            time_seconds = (
                index
                *
                estimated_spacing
            )

            frame_index = int(
                time_seconds
                *
                sample_rate
                /
                hop_size
            )

            filtered.append(
                frame_index
            )


    # Convert analysis-frame positions back to samples.
    onset_samples = [
        max(
            0,
            int(
                frame
                *
                hop_size
            )
        )
        for frame
        in filtered
    ]


    return onset_samples


# =========================================================
# FIND ONLY mf GUITAR RECORDINGS
# =========================================================

files = sorted(
    SOURCE_FOLDER.glob(
        "Guitar.mf.*.aif"
    )
)


print()
print("=" * 65)
print("🎸 MUSAID REAL GUITAR CONVERTER")
print("=" * 65)

print(
    f"Found {len(files)} mf guitar scale recordings."
)

print()


# =========================================================
# OUTPUT TRACKING
# =========================================================

converted = 0
failed = 0

# Some pitches are recorded on more than one guitar string.
# Once we have a clean sample, we keep the first one instead
# of repeatedly overwriting it.
created_pitches = set()


# =========================================================
# PROCESS EACH CHROMATIC SCALE FILE
# =========================================================

filename_pattern = re.compile(
    r"Guitar\.mf\."
    r"([^.]+)\."
    r"([A-G](?:b)?\d+)"
    r"([A-G](?:b)?\d+)"
    r"\.aif$",
    re.IGNORECASE
)


for source_file in files:

    match = filename_pattern.fullmatch(
        source_file.name
    )


    if not match:

        print(
            f"⚠️ Could not parse: "
            f"{source_file.name}"
        )

        failed += 1

        continue


    string_name = (
        match.group(1)
    )

    start_pitch = (
        match.group(2)
    )

    end_pitch = (
        match.group(3)
    )


    pitches = build_pitch_range(
        start_pitch,
        end_pitch
    )


    print(
        f"🎸 {source_file.name}"
    )

    print(
        f"   String: {string_name}"
    )

    print(
        f"   Range: "
        f"{start_pitch} → {end_pitch}"
    )

    print(
        f"   Expected notes: "
        f"{len(pitches)}"
    )


    try:

        audio, sample_rate = (
            sf.read(
                source_file
            )
        )


        onset_samples = (
            detect_note_onsets(
                audio,
                sample_rate,
                len(pitches)
            )
        )


        # -------------------------------------------------
        # SPLIT RECORDING INTO INDIVIDUAL NOTES
        # -------------------------------------------------

        for index, pitch in enumerate(
            pitches
        ):

            # If this pitch was already obtained from
            # another string, don't overwrite it.
            if pitch in created_pitches:

                continue


            start_sample = (
                onset_samples[
                    index
                ]
            )


            # Start slightly before the detected attack.
            attack_padding = int(
                sample_rate
                *
                0.025
            )

            start_sample = max(
                0,
                start_sample
                -
                attack_padding
            )


            if (
                index + 1
                <
                len(onset_samples)
            ):

                end_sample = (
                    onset_samples[
                        index + 1
                    ]
                    -
                    int(
                        sample_rate
                        *
                        0.04
                    )
                )

            else:

                # Keep up to roughly 2.5 seconds of the
                # final guitar note.
                end_sample = min(
                    len(audio),
                    start_sample
                    +
                    int(
                        sample_rate
                        *
                        2.5
                    )
                )


            if (
                end_sample
                <=
                start_sample
            ):

                continue


            note_audio = audio[
                start_sample:
                end_sample
            ]


            # -------------------------------------------------
            # Trim only excessive silence at the ending.
            # Keep the natural guitar decay.
            # -------------------------------------------------

            maximum_length = int(
                sample_rate
                *
                2.6
            )

            if (
                len(note_audio)
                >
                maximum_length
            ):

                note_audio = (
                    note_audio[
                        :maximum_length
                    ]
                )


            # -------------------------------------------------
            # Tiny fade-in / fade-out to avoid clicks.
            # -------------------------------------------------

            fade_samples = min(
                int(
                    sample_rate
                    *
                    0.008
                ),
                len(note_audio) // 4
            )


            if (
                fade_samples > 0
            ):

                fade_in = np.linspace(
                    0,
                    1,
                    fade_samples
                )

                fade_out = np.linspace(
                    1,
                    0,
                    fade_samples
                )


                if (
                    note_audio.ndim > 1
                ):

                    note_audio[
                        :fade_samples
                    ] *= fade_in[
                        :,
                        None
                    ]

                    note_audio[
                        -fade_samples:
                    ] *= fade_out[
                        :,
                        None
                    ]

                else:

                    note_audio[
                        :fade_samples
                    ] *= fade_in

                    note_audio[
                        -fade_samples:
                    ] *= fade_out


            output_file = (
                OUTPUT_FOLDER
                /
                f"{pitch}.wav"
            )


            sf.write(
                output_file,
                note_audio,
                sample_rate,
                format="WAV",
                subtype="PCM_16"
            )


            created_pitches.add(
                pitch
            )

            converted += 1


            print(
                f"      ✅ {pitch}.wav"
            )


    except Exception as error:

        print(
            f"      ❌ {error}"
        )

        failed += 1


    print()


# =========================================================
# SUMMARY
# =========================================================

print("=" * 65)

print(
    f"🎸 Unique guitar pitches created: "
    f"{len(created_pitches)}"
)

print(
    f"✅ Converted: {converted}"
)

print(
    f"❌ Failed files: {failed}"
)

print()

print(
    "📁 Guitar WAV folder:"
)

print(
    OUTPUT_FOLDER
)

print("=" * 65)
print()