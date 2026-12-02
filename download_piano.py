from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


# =========================================================
# SETTINGS
# =========================================================

PAGE_URL = (
    "https://theremin.music.uiowa.edu/MISpiano.html"
)

OUTPUT_FOLDER = Path(
    r"C:\Users\trini\OneDrive\Documents"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# DOWNLOAD PAGE
# =========================================================

print()
print("=" * 60)
print("🎹 MUSAID PIANO DOWNLOADER")
print("=" * 60)
print()

print("Loading University of Iowa piano page...")

response = requests.get(
    PAGE_URL,
    timeout=30
)

response.raise_for_status()


# =========================================================
# FIND ONLY Piano.mf FILES
# =========================================================

soup = BeautifulSoup(
    response.text,
    "html.parser"
)

piano_links = []


for link in soup.find_all(
    "a",
    href=True
):

    href = link["href"]

    filename = Path(
        href
    ).name

    if (
        filename.startswith(
            "Piano.mf."
        )
        and
        filename.lower().endswith(
            (
                ".aif",
                ".aiff"
            )
        )
    ):

        full_url = urljoin(
            PAGE_URL,
            href
        )

        piano_links.append(
            (
                filename,
                full_url
            )
        )


# Remove duplicates
piano_links = sorted(
    set(
        piano_links
    )
)


print(
    f"🎹 Found {len(piano_links)} "
    f"Piano.mf samples."
)

print()


if not piano_links:

    raise RuntimeError(
        "No Piano.mf audio files were found."
    )


# =========================================================
# DOWNLOAD EACH FILE
# =========================================================

downloaded = 0
already_exists = 0
failed = 0


for index, (
    filename,
    file_url
) in enumerate(
    piano_links,
    start=1
):

    destination = (
        OUTPUT_FOLDER
        /
        filename
    )


    print(
        f"[{index}/{len(piano_links)}] "
        f"{filename}"
    )


    if (
        destination.exists()
        and
        destination.stat().st_size > 0
    ):

        print(
            "   ⏭️ Already downloaded."
        )

        already_exists += 1

        continue


    try:

        with requests.get(
            file_url,
            stream=True,
            timeout=90
        ) as audio_response:

            audio_response.raise_for_status()

            total_bytes = int(
                audio_response.headers.get(
                    "content-length",
                    0
                )
            )

            downloaded_bytes = 0


            with open(
                destination,
                "wb"
            ) as output_file:

                for chunk in (
                    audio_response.iter_content(
                        chunk_size=1024 * 256
                    )
                ):

                    if not chunk:
                        continue

                    output_file.write(
                        chunk
                    )

                    downloaded_bytes += (
                        len(
                            chunk
                        )
                    )


            if total_bytes > 0:

                size_mb = (
                    downloaded_bytes
                    /
                    (
                        1024 * 1024
                    )
                )

                print(
                    f"   ✅ Downloaded "
                    f"{size_mb:.1f} MB"
                )

            else:

                print(
                    "   ✅ Downloaded."
                )


        downloaded += 1


    except Exception as error:

        failed += 1

        print(
            f"   ❌ Failed: {error}"
        )

        # Remove incomplete file
        if destination.exists():

            try:
                destination.unlink()
            except Exception:
                pass


# =========================================================
# SUMMARY
# =========================================================

print()
print("=" * 60)

print(
    f"✅ Downloaded:      {downloaded}"
)

print(
    f"⏭️ Already existed: {already_exists}"
)

print(
    f"❌ Failed:          {failed}"
)

print()

print(
    "📁 Piano source files saved to:"
)

print(
    OUTPUT_FOLDER
)

print("=" * 60)
print()