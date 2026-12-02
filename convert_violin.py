from pathlib import Path
import re
import soundfile as sf


# =========================================================
# PATHS
# =========================================================

SOURCE_FOLDER = Path(
    r"C:\Users\trini\OneDrive\Documents"
)

OUTPUT_FOLDER = Path(
    r"C:\Users\trini\OneDrive\Documents\MusAid\static\audio\violin"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# VIOLIN STRING PRIORITY
# =========================================================
#
# Some pitches can be played on more than one violin string.
# We only need ONE recording per pitch for MusAid.
#
# Priority prefers a natural/common string position while still
# allowing the complete range to be filled by all four strings.
# =========================================================

STRING_PRIORITY = {
    "sulG": 1,
    "sulD": 2,
    "sulA": 3,
    "sulE": 4
}


# =========================================================
# FIND ALL FOUR ARCO VIOLIN STRING SETS
# =========================================================

all_files = []

for string_name in STRING_PRIORITY:

    found_files = sorted(
        SOURCE_FOLDER.glob(
            f"Violin.arco.ff.{string_name}.*.aif"
        )
    )

    print(
        f"🎻 {string_name}: "
        f"{len(found_files)} samples found"
    )

    all_files.extend(
        found_files
    )


print()
print("=" * 60)
print("🎻 MUSAID FULL VIOLIN CONVERTER")
print("=" * 60)

print(
    f"Total source samples found: "
    f"{len(all_files)}"
)

print()


# =========================================================
# COLLECT AVAILABLE RECORDINGS
# =========================================================

pitch_candidates = {}

pattern = re.compile(
    r"Violin\.arco\.ff\."
    r"(sulG|sulD|sulA|sulE)"
    r"\."
    r"([A-G](?:b|#)?\d)"
    r"\.stereo\.aif$",
    re.IGNORECASE
)


for source_file in all_files:

    match = pattern.search(
        source_file.name
    )

    if not match:

        print(
            f"⚠️ Unrecognized filename: "
            f"{source_file.name}"
        )

        continue


    string_name = (
        match.group(1)
    )

    note_name = (
        match.group(2)
    )


    if note_name not in pitch_candidates:

        pitch_candidates[
            note_name
        ] = []


    pitch_candidates[
        note_name
    ].append({
        "file":
            source_file,

        "string":
            string_name,

        "priority":
            STRING_PRIORITY[
                string_name
            ]
    })


# =========================================================
# CHOOSE ONE SAMPLE PER PITCH
# =========================================================

selected_samples = {}


for note_name, candidates in pitch_candidates.items():

    # Prefer the highest-numbered available string where possible.
    # This avoids repeatedly replacing the same WAV when a pitch
    # appears on multiple strings.

    chosen = sorted(
        candidates,
        key=lambda item:
            item[
                "priority"
            ],
        reverse=True
    )[0]

    selected_samples[
        note_name
    ] = chosen


print(
    f"Unique violin pitches found: "
    f"{len(selected_samples)}"
)

print()


# =========================================================
# CONVERT AIFF/AIF → WAV
# =========================================================

converted = 0
failed = 0


for note_name in sorted(
    selected_samples.keys()
):

    sample_info = (
        selected_samples[
            note_name
        ]
    )

    source_file = (
        sample_info[
            "file"
        ]
    )

    string_name = (
        sample_info[
            "string"
        ]
    )

    output_file = (
        OUTPUT_FOLDER
        /
        f"{note_name}.wav"
    )


    try:

        audio_data, sample_rate = (
            sf.read(
                source_file
            )
        )


        sf.write(
            output_file,
            audio_data,
            sample_rate,
            format="WAV",
            subtype="PCM_16"
        )


        print(
            f"✅ {note_name}.wav"
        )

        print(
            f"   Source: {string_name}"
        )

        converted += 1


    except Exception as error:

        print(
            f"❌ Failed: "
            f"{source_file.name}"
        )

        print(
            f"   {error}"
        )

        failed += 1


# =========================================================
# SUMMARY
# =========================================================

print()
print("=" * 60)

print(
    f"🎻 Unique pitches: "
    f"{len(selected_samples)}"
)

print(
    f"✅ Converted:      "
    f"{converted}"
)

print(
    f"❌ Failed:         "
    f"{failed}"
)

print()

print(
    "📁 Output folder:"
)

print(
    OUTPUT_FOLDER
)

print("=" * 60)
print()