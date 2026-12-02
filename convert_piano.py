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
    r"C:\Users\trini\OneDrive\Documents\MusAid\static\audio\piano"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# FIND ALL Piano.mf AIFF FILES
# =========================================================

files = sorted(
    list(
        SOURCE_FOLDER.glob(
            "Piano.mf.*.aiff"
        )
    )
    +
    list(
        SOURCE_FOLDER.glob(
            "Piano.mf.*.aif"
        )
    )
)


print()
print("=" * 60)
print("🎹 MUSAID PIANO CONVERTER")
print("=" * 60)

print(
    f"Found {len(files)} piano samples."
)

print()


# =========================================================
# CONVERT AIFF → WAV
# =========================================================

converted = 0
skipped = 0
failed = 0


for source_file in files:

    # Example:
    # Piano.mf.C4.aiff
    # Piano.mf.Db4.aiff

    match = re.search(
        r"Piano\.mf\.([A-G](?:b|#)?-?\d+)\.(?:aif|aiff)$",
        source_file.name,
        re.IGNORECASE
    )

    if not match:

        print(
            f"⚠️ Skipped: "
            f"{source_file.name}"
        )

        skipped += 1
        continue


    note_name = match.group(1)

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
            f"✅ {source_file.name}"
        )

        print(
            f"   → {note_name}.wav"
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
    f"🎹 Converted: {converted}"
)

print(
    f"⚠️ Skipped:   {skipped}"
)

print(
    f"❌ Failed:    {failed}"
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