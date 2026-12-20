from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    send_from_directory
)

import os
import time
import traceback
import json
import copy
import statistics
from collections import defaultdict

import cv2
import numpy as np

from ultralytics import YOLO
from werkzeug.utils import secure_filename

from symbol_detection import detect_symbols
from staff_grouping import build_staff_groups
from pitch_recognition import recognize_pitches
from key_signature import apply_key_signatures
from written_accidentals import apply_written_accidentals


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)
app.secret_key = "musaid-secret-key-2026"


# ============================================================
# CONFIGURATION
# ============================================================

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
MODEL_FOLDER = "models"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MODEL_FOLDER"] = MODEL_FOLDER

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)


# ============================================================
# LOAD YOLO MODELS
# ============================================================
#
# MusAid ships three YOLOv8n models, all trained for 80 epochs
# with the same 136 classes. The user picks one on the home
# page. Each model is loaded the first time it is used and
# then kept in memory.
#
# A model is offered only if its file is in the models folder.
# The original models/best.pt is kept as a fallback, so the
# app still works before the three new files are added.

MODEL_CHOICES = {

    "printed": {
        "label": "Printed",
        "description": "Best for printed or typeset sheet music.",
        "file": "A_printed_best.pt"
    },

    "handwritten": {
        "label": "Handwritten",
        "description": "Best for handwritten sheet music.",
        "file": "B_handwritten_best.pt"
    },

    "unified": {
        "label": "Unified",
        "description": "Trained on printed and handwritten together.",
        "file": "C_unified_best.pt"
    },

    "original": {
        "label": "Original",
        "description": "The first MusAid model (models/best.pt).",
        "file": "best.pt"
    }
}

# The first available one in this order is the default.
# Printed scored best on its test set.
DEFAULT_MODEL_ORDER = [
    "printed",
    "unified",
    "handwritten",
    "original"
]

loaded_models = {}


def model_path(
    model_key
):

    return os.path.join(
        MODEL_FOLDER,
        MODEL_CHOICES[model_key]["file"]
    )


def available_model_keys():
    """
    Models whose weight file exists. The original best.pt is
    only offered when none of the three new models is there.
    """

    keys = [
        key
        for key in MODEL_CHOICES
        if key != "original"
        and os.path.exists(model_path(key))
    ]

    if (
        not keys
        and os.path.exists(model_path("original"))
    ):

        keys = ["original"]

    return keys


def default_model_key():

    available = available_model_keys()

    for key in DEFAULT_MODEL_ORDER:

        if key in available:

            return key

    return None


def resolve_model_key(
    requested_key
):
    """
    Turns whatever the browser sent into a model key that
    exists, falling back to the default.
    """

    key = str(
        requested_key or ""
    ).strip().lower()

    if key in available_model_keys():

        return key

    return default_model_key()


def get_model(
    model_key
):
    """
    Returns the loaded YOLO model for model_key, loading it
    the first time. Returns None if it can't be loaded.
    """

    if model_key is None:

        return None

    if model_key in loaded_models:

        return loaded_models[model_key]

    path = model_path(model_key)

    try:

        if not os.path.exists(path):

            print(
                f"❌ Model not found: {path}"
            )

            return None

        print(
            f"🔄 Loading {model_key} model from: {path}"
        )

        loaded_models[model_key] = YOLO(
            path
        )

        print(
            f"✅ MusAid {model_key} model loaded."
        )

        return loaded_models[model_key]

    except Exception as error:

        print(
            f"❌ Model loading error ({model_key}): {error}"
        )

        return None


def model_options():
    """
    The model list the home page shows.
    """

    return [
        {
            "key": key,
            "label": MODEL_CHOICES[key]["label"],
            "description": MODEL_CHOICES[key]["description"]
        }
        for key in available_model_keys()
    ]


# Load the default model at start-up so the first scan is fast.
get_model(
    default_model_key()
)


# ============================================================
# MAIN ROUTES
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        model_options=model_options(),
        default_model=default_model_key()
    )


@app.route("/scanner")
def scanner():

    return render_template(
        "scanner.html"
    )


@app.route("/upload-page")
def upload_page():

    return render_template(
        "upload.html"
    )


# ============================================================
# UPLOAD ROUTE
# ============================================================

@app.route(
    "/upload",
    methods=["POST"]
)
def upload():

    if (
        "sheet_music"
        not in request.files
    ):

        return (
            "No image uploaded."
        )

    image_file = request.files[
        "sheet_music"
    ]

    if image_file.filename == "":

        return (
            "No selected image."
        )

    source_type = str(
        request.form.get(
            "source_type",
            "upload"
        )
    ).strip().lower()

    if source_type not in {
        "upload",
        "camera"
    }:
        source_type = "upload"

    print(
        "📥 Source type:",
        source_type
    )

    model_key = resolve_model_key(
        request.form.get(
            "model"
        )
    )

    print(
        "🧠 Model:",
        model_key
    )

    filename = secure_filename(
        image_file.filename
    )

    timestamp = int(
        time.time()
    )

    unique_filename = (
        f"{timestamp}_{filename}"
    )

    image_path = os.path.join(
        app.config[
            "UPLOAD_FOLDER"
        ],
        unique_filename
    )

    image_file.save(
        image_path
    )

    print(
        f"✅ Image saved: "
        f"{image_path}"
    )

    result = process_sheet_music(
        image_path=
            image_path,

        source_type=
            source_type,

        model_key=
            model_key
    )

    # ========================================================
    # KEEP FLASK SESSION SMALL
    # ========================================================

    if result.get(
        "success"
    ):

        session["result"] = {

            "success":
                True,

            # Used for a friendly download file name.
            "sheet_name":
                "camera-scan"
                if source_type == "camera"
                else os.path.splitext(filename)[0] or "sheet",

            "annotated_image":
                result.get(
                    "annotated_image"
                ),

            "json_file":
                result.get(
                    "json_file"
                ),

            "total_detections":
                result.get(
                    "total_detections",
                    0
                ),

            "recognized_notes":
                result.get(
                    "recognized_notes",
                    0
                ),

            "staff_count":
                result.get(
                    "staff_count",
                    0
                ),

            "key_signature":
                result.get(
                    "key_signature",
                    "None"
                ),

            "written_accidentals":
                result.get(
                    "written_accidentals",
                    0
                ),

            "accidentals_applied":
                result.get(
                    "accidentals_applied",
                    0
                ),

            "unmatched_accidentals":
                result.get(
                    "unmatched_accidentals",
                    0
                ),

            "duplicate_accidentals_removed":
                result.get(
                    "duplicate_accidentals_removed",
                    0
                ),

            "model_used":
                result.get(
                    "model_used",
                    "YOLOv8 + MusAid OMR"
                ),

            "layout_profile":
                result.get(
                    "layout_profile",
                    "Automatic"
                ),

            "detections":
                [],

            "notes":
                []
        }

    else:

        session["result"] = {

            "success":
                False,

            "error":
                result.get(
                    "error",
                    "Recognition failed."
                ),

            "detections":
                [],

            "notes":
                [],

            "total_detections":
                0,

            "recognized_notes":
                0
        }

    session.modified = True

    print(
        "📊 Recognition result "
        "stored in session."
    )

    return redirect(
        url_for(
            "loading"
        )
    )


# ============================================================
# LOADING PAGE
# ============================================================

@app.route("/loading")
def loading():

    return render_template(
        "loading.html"
    )


# ============================================================
# RESULT PAGE
# ============================================================

@app.route("/result")
def result():

    result_data = session.get(
        "result"
    )

    print(
        "📊 Result page accessed."
    )

    print(
        "Result available:",
        result_data is not None
    )

    return render_template(
        "result.html",
        result=result_data
    )


# ============================================================
# SERVE OUTPUT FILES
# ============================================================

@app.route(
    "/outputs/<filename>"
)
def serve_output(
    filename
):

    return send_from_directory(
        app.config[
            "OUTPUT_FOLDER"
        ],
        filename
    )


# ============================================================
# SERVE UPLOADED FILES
# ============================================================

@app.route(
    "/uploads/<filename>"
)
def serve_upload(
    filename
):

    return send_from_directory(
        app.config[
            "UPLOAD_FOLDER"
        ],
        filename
    )


# ============================================================
# MODEL STATUS
# ============================================================

@app.route(
    "/model-status"
)
def model_status():

    lines = [
        f"Default model: {default_model_key()}"
    ]

    for key in MODEL_CHOICES:

        state = (
            "loaded" if key in loaded_models
            else "available" if os.path.exists(model_path(key))
            else "missing"
        )

        lines.append(
            f"{key} ({MODEL_CHOICES[key]['file']}): {state}"
        )

    return (
        "\n".join(lines),
        200,
        {"Content-Type": "text/plain; charset=utf-8"}
    )


# ============================================================
# BASIC HELPERS
# ============================================================

def drawable_label(
    text
):
    """
    OpenCV's built-in fonts cannot draw music symbols, so
    F♯4 would be drawn as "F?4". Swap them for plain text.
    """

    return (
        str(text)
        .replace("♯", "#")
        .replace("♭", "b")
        .replace("♮", "")
    )


def remove_false_noteheads(
    notes,
    detections=None,
    small_width_ratio=0.65,
    small_max_confidence=0.60,
    duplicate_x_ratio=0.60,
    duplicate_y_ratio=0.90,
    time_signature_gap_ratio=1.6
):
    """
    Cleans up notes after pitch recognition.

    0. Time signatures: the model sometimes reads time-signature
       digits (e.g. 6/8) as stacked whole notes. A time signature
       sits right after the clef / key signature, so a stemless
       (whole-note shaped) "note" starting less than
       time_signature_gap_ratio staff spaces after the clef or
       key signature on its staff is dropped. Real notes leave a
       wider gap.

    1. Specks and rests: a "notehead" much narrower than the
       typical notehead on its staff AND detected with low
       confidence is almost always a rest, dot or speck.

    2. Same-pitch duplicates: two detections on the same staff
       with the same pitch at nearly the same spot are the same
       notehead found twice (a chord can't hold the same note
       twice). The more confident one is kept.

    Returns (kept_notes, removed) where removed lists
    (note, reason) pairs for the debug log.
    """

    def confidence_of(note):

        value = float(
            note.get(
                "confidence",
                0.0
            )
        )

        return value / 100.0 if value > 1.0 else value

    def width_of(note):

        return max(
            0.0,
            float(note["x2"]) - float(note["x1"])
        )

    removed = []

    # ---- Rule 0: time-signature digits ----
    prefix_symbols = [
        detection
        for detection in (detections or [])
        if str(
            detection.get(
                "class_name",
                ""
            )
        ).startswith(
            ("clef", "key")
        )
    ]

    def gap_after_prefix(note):
        """
        Distance (px) from the right edge of the nearest clef or
        key-signature symbol on the note's staff to the note's
        left edge. None if there is no such symbol to its left.
        """

        lines = note.get(
            "staff_lines"
        ) or []

        spacing = float(
            note.get(
                "line_spacing",
                0.0
            )
            or 0.0
        )

        if (
            len(lines) < 2
            or spacing <= 0
        ):

            return None

        top = min(lines) - spacing
        bottom = max(lines) + spacing
        note_left = float(note["x1"])

        best_edge = None

        for symbol in prefix_symbols:

            center_y = (
                float(symbol["y1"])
                +
                float(symbol["y2"])
            ) / 2

            right_edge = float(
                symbol["x2"]
            )

            if (
                top <= center_y <= bottom
                and right_edge <= note_left + spacing * 0.25
                and (
                    best_edge is None
                    or right_edge > best_edge
                )
            ):

                best_edge = right_edge

        if best_edge is None:

            return None

        return note_left - best_edge

    if prefix_symbols:

        after_time_signature = []

        for note in notes:

            symbol_name = str(
                note.get(
                    "symbol",
                    ""
                )
            )

            spacing = float(
                note.get(
                    "line_spacing",
                    0.0
                )
                or 0.0
            )

            gap = gap_after_prefix(
                note
            )

            if (
                "Whole" in symbol_name
                and gap is not None
                and spacing > 0
                and gap < spacing * time_signature_gap_ratio
            ):

                removed.append(
                    (
                        note,
                        "right after the clef/key signature "
                        "(likely a time signature)"
                    )
                )

                continue

            after_time_signature.append(
                note
            )

        notes = after_time_signature

    # Typical notehead width per staff (median).
    widths_by_staff = defaultdict(list)

    for note in notes:

        widths_by_staff[
            note.get("staff_number")
        ].append(
            width_of(note)
        )

    median_width = {
        staff: statistics.median(widths)
        for staff, widths in widths_by_staff.items()
        if widths
    }

    # ---- Rule 1: specks / rests ----
    after_specks = []

    for note in notes:

        typical = median_width.get(
            note.get("staff_number"),
            0.0
        )

        is_small = (
            typical > 0
            and width_of(note) < typical * small_width_ratio
        )

        if (
            is_small
            and confidence_of(note) < small_max_confidence
        ):

            removed.append(
                (
                    note,
                    "too small for a notehead (likely a rest or speck)"
                )
            )

            continue

        after_specks.append(
            note
        )

    # ---- Rule 2: same-pitch duplicates ----
    kept = []

    for note in sorted(
        after_specks,
        key=confidence_of,
        reverse=True
    ):

        staff = note.get("staff_number")
        typical = median_width.get(staff, 0.0)
        spacing = float(
            note.get(
                "line_spacing",
                0.0
            )
            or 0.0
        )

        duplicate_of = None

        for existing in kept:

            if (
                existing.get("staff_number") != staff
                or existing.get("pitch") != note.get("pitch")
            ):

                continue

            dx = abs(
                float(existing["center_x"])
                -
                float(note["center_x"])
            )

            dy = abs(
                float(existing["center_y"])
                -
                float(note["center_y"])
            )

            if (
                typical > 0
                and spacing > 0
                and dx < typical * duplicate_x_ratio
                and dy < spacing * duplicate_y_ratio
            ):

                duplicate_of = existing
                break

        if duplicate_of is not None:

            removed.append(
                (
                    note,
                    "duplicate of a stronger "
                    + str(duplicate_of.get("pitch"))
                    + " detection"
                )
            )

            continue

        kept.append(
            note
        )

    kept.sort(
        key=lambda item: (
            item["staff_number"],
            item["center_x"],
            item["center_y"]
        )
    )

    return kept, removed


def clamp(
    value,
    minimum,
    maximum
):

    return max(
        minimum,
        min(
            maximum,
            value
        )
    )


def group_notes_by_staff(
    recognized_notes
):

    grouped = {}

    for note in recognized_notes:

        staff_number = int(
            note.get(
                "staff_number",
                0
            )
        )

        grouped.setdefault(
            staff_number,
            []
        ).append(
            note
        )

    for staff_number in grouped:

        grouped[
            staff_number
        ].sort(
            key=lambda note:
                float(
                    note.get(
                        "center_x",
                        0
                    )
                )
        )

    return grouped


# ============================================================
# DETECT IF SCORE LOOKS LIKE PIANO / GRAND STAFF
# ============================================================


# ============================================================
# DENSE-SHEET VISUAL STAFF CORRECTION
# ============================================================

def detect_visual_staff_bands_for_dense_sheet(
    image
):
    """
    Detect actual five-line staff systems directly from the image.

    IMPORTANT:
    This helper is used ONLY for dense sheets such as Vivaldi.
    Canon/simple sheets keep the exact original layout behavior.
    """

    if image is None:
        return []

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV
        + cv2.THRESH_OTSU
    )

    height, width = binary.shape[:2]

    kernel_width = max(
        25,
        int(
            round(
                width * 0.08
            )
        )
    )

    horizontal_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                kernel_width,
                1
            )
        )
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    row_strength = np.count_nonzero(
        horizontal,
        axis=1
    )

    strength_threshold = max(
        20,
        int(
            round(
                width * 0.12
            )
        )
    )

    candidate_rows = [
        row
        for row, strength
        in enumerate(
            row_strength
        )
        if strength >= strength_threshold
    ]

    if not candidate_rows:
        return []

    # Collapse thick horizontal lines into one Y value.
    groups = []
    current = [
        candidate_rows[0]
    ]

    for row in candidate_rows[1:]:

        if row <= current[-1] + 2:

            current.append(
                row
            )

        else:

            groups.append(
                current
            )

            current = [
                row
            ]

    groups.append(
        current
    )

    line_centers = [
        float(
            np.mean(
                group
            )
        )
        for group
        in groups
    ]

    if len(line_centers) < 4:
        return []

    # Estimate ordinary staff-line spacing.
    small_gaps = []

    for index in range(
        len(line_centers) - 1
    ):

        gap = (
            line_centers[index + 1]
            -
            line_centers[index]
        )

        if 2 <= gap <= 30:

            small_gaps.append(
                gap
            )

    if small_gaps:

        typical_spacing = float(
            statistics.median(
                small_gaps
            )
        )

    else:

        typical_spacing = 6.0

    typical_spacing = max(
        3.0,
        typical_spacing
    )

    maximum_staff_gap = max(
        10.0,
        typical_spacing * 2.3
    )

    # Group neighboring long horizontal lines into systems.
    systems = []
    current_system = [
        line_centers[0]
    ]

    for line_y in line_centers[1:]:

        gap = (
            line_y
            -
            current_system[-1]
        )

        if gap <= maximum_staff_gap:

            current_system.append(
                line_y
            )

        else:

            systems.append(
                current_system
            )

            current_system = [
                line_y
            ]

    systems.append(
        current_system
    )

    bands = []

    for system in systems:

        if len(system) < 4:
            continue

        # Most staffs give 5 lines. A 6-line group can happen from
        # a nearby horizontal artifact, but its center is still useful.
        if len(system) <= 6:

            chunks = [
                system
            ]

        else:

            chunks = []

            start = 0

            while (
                start + 4
                <
                len(system)
            ):

                chunks.append(
                    system[
                        start:
                        start + 5
                    ]
                )

                start += 5

        for chunk in chunks:

            if len(chunk) < 4:
                continue

            top = float(
                min(
                    chunk
                )
            )

            bottom = float(
                max(
                    chunk
                )
            )

            bands.append({
                "top":
                    top,

                "bottom":
                    bottom,

                "center":
                    (
                        top
                        +
                        bottom
                    )
                    / 2.0
            })

    bands.sort(
        key=lambda band:
            band[
                "center"
            ]
    )

    return bands


def prepare_dense_layout_notes(
    image,
    recognized_notes
):
    """
    Makes layout-only copies of notes for dense scores.

    The musical recognition result is NOT changed.

    We only temporarily change staff_number in the copied notes so
    red labels are attached to the actual visual staff system.
    Original staff_number is stored and restored before returning
    the final web data.
    """

    copied_notes = [
        copy.deepcopy(
            note
        )
        for note
        in recognized_notes
    ]

    bands = (
        detect_visual_staff_bands_for_dense_sheet(
            image
        )
    )

    original_staff_numbers = sorted(
        {
            int(
                note.get(
                    "staff_number",
                    0
                )
            )
            for note
            in copied_notes
            if int(
                note.get(
                    "staff_number",
                    0
                )
            ) > 0
        }
    )

    # Safety:
    # only activate correction when visual detection found roughly
    # the same number of systems as OMR staff grouping.
    if (
        not bands
        or
        not original_staff_numbers
        or
        abs(
            len(bands)
            -
            len(
                original_staff_numbers
            )
        ) > 1
    ):

        return copied_notes

    for note in copied_notes:

        original_staff = int(
            note.get(
                "staff_number",
                0
            )
        )

        note[
            "_original_staff_number"
        ] = original_staff

        note_y = float(
            note.get(
                "center_y",
                0
            )
        )

        nearest_index = min(
            range(
                len(bands)
            ),
            key=lambda index:
                abs(
                    note_y
                    -
                    bands[
                        index
                    ][
                        "center"
                    ]
                )
        )

        # The layout staff IDs only need to be consistent and ordered.
        note[
            "staff_number"
        ] = (
            nearest_index + 1
        )

        # Use the detected staff lines for layout geometry only.
        band = bands[
            nearest_index
        ]

        staff_top = float(
            band[
                "top"
            ]
        )

        staff_bottom = float(
            band[
                "bottom"
            ]
        )

        spacing = max(
            3.0,
            (
                staff_bottom
                -
                staff_top
            )
            / 4.0
        )

        note[
            "staff_lines"
        ] = [
            staff_top
            +
            (
                spacing
                *
                index
            )
            for index
            in range(
                5
            )
        ]

    return copied_notes


def detect_piano_like_score(
    recognized_notes
):
    """
    Piano-like score is assumed when both
    treble and bass clefs occur in the page.
    """

    clefs = set()

    for note in recognized_notes:

        clef = str(
            note.get(
                "clef_name",
                ""
            )
        ).lower()

        if clef:

            clefs.add(
                clef
            )

    has_treble = any(
        (
            "g" in clef
            or
            "treble" in clef
        )
        for clef
        in clefs
    )

    has_bass = any(
        (
            "f" in clef
            or
            "bass" in clef
        )
        for clef
        in clefs
    )

    return (
        has_treble
        and has_bass
    )


# ============================================================
# GET TRUE STAFF / MUSIC GEOMETRY
# ============================================================

def get_staff_geometry(
    recognized_notes
):
    """
    Determines each staff's actual musical range.

    We look at BOTH:
        staff lines
        note bounding boxes

    This is important when notes use ledger lines
    above or below the five-line staff.
    """

    grouped = group_notes_by_staff(
        recognized_notes
    )

    geometry = []

    for (
        staff_number,
        notes
    ) in grouped.items():

        line_values = []

        note_top_values = []
        note_bottom_values = []

        for note in notes:

            staff_lines = note.get(
                "staff_lines",
                []
            )

            if staff_lines:

                line_values.extend(
                    float(line)
                    for line
                    in staff_lines
                )

            if "y1" in note:

                note_top_values.append(
                    float(
                        note["y1"]
                    )
                )

            if "y2" in note:

                note_bottom_values.append(
                    float(
                        note["y2"]
                    )
                )

        # ----------------------------------------------------
        # FIVE-LINE STAFF RANGE
        # ----------------------------------------------------

        if line_values:

            staff_top = min(
                line_values
            )

            staff_bottom = max(
                line_values
            )

        else:

            centers = [
                float(
                    note.get(
                        "center_y",
                        0
                    )
                )
                for note
                in notes
            ]

            average_y = float(
                np.mean(
                    centers
                )
            )

            staff_top = (
                average_y - 12
            )

            staff_bottom = (
                average_y + 12
            )

        # ----------------------------------------------------
        # ACTUAL MUSIC EXTREMES
        # ----------------------------------------------------

        music_top = staff_top

        music_bottom = staff_bottom

        if note_top_values:

            music_top = min(
                music_top,
                min(
                    note_top_values
                )
            )

        if note_bottom_values:

            music_bottom = max(
                music_bottom,
                max(
                    note_bottom_values
                )
            )

        # Safety around low ledger notes/stems.
        music_top -= 5
        music_bottom += 7

        staff_center = (
            staff_top
            +
            staff_bottom
        ) / 2.0

        geometry.append({

            "staff_number":
                staff_number,

            "staff_top":
                float(
                    staff_top
                ),

            "staff_bottom":
                float(
                    staff_bottom
                ),

            "music_top":
                float(
                    music_top
                ),

            "music_bottom":
                float(
                    music_bottom
                ),

            "center":
                float(
                    staff_center
                )
        })

    geometry.sort(
        key=lambda item:
            item[
                "center"
            ]
    )

    return geometry


# ============================================================
# ANALYZE STAFF DENSITY
# ============================================================

def analyze_staff_density(
    notes,
    image_width
):
    """
    Determines whether a staff is:

        SIMPLE
        NORMAL
        DENSE

    using actual number of notes and
    horizontal distance between notes.
    """

    if not notes:

        return {

            "profile":
                "SIMPLE",

            "note_count":
                0,

            "median_gap":
                image_width,

            "density":
                0
        }

    sorted_notes = sorted(
        notes,
        key=lambda note:
            float(
                note.get(
                    "center_x",
                    0
                )
            )
    )

    note_count = len(
        sorted_notes
    )

    gaps = []

    for index in range(
        len(
            sorted_notes
        ) - 1
    ):

        first_x = float(
            sorted_notes[
                index
            ].get(
                "center_x",
                0
            )
        )

        second_x = float(
            sorted_notes[
                index + 1
            ].get(
                "center_x",
                0
            )
        )

        gap = (
            second_x
            -
            first_x
        )

        if gap > 0:

            gaps.append(
                gap
            )

    if gaps:

        median_gap = float(
            statistics.median(
                gaps
            )
        )

    else:

        median_gap = float(
            image_width
        )

    notes_per_1000 = (
        note_count
        /
        max(
            image_width,
            1
        )
        *
        1000
    )

    # ========================================================
    # PROFILE RULES
    # ========================================================

    if (
        notes_per_1000 <= 20
        and
        median_gap >= 24
    ):

        profile = (
            "SIMPLE"
        )

    elif (
        notes_per_1000 <= 32
        and
        median_gap >= 15
    ):

        profile = (
            "NORMAL"
        )

    else:

        profile = (
            "DENSE"
        )

    return {

        "profile":
            profile,

        "note_count":
            note_count,

        "median_gap":
            median_gap,

        "density":
            notes_per_1000
    }


# ============================================================
# PROFILE SETTINGS
# ============================================================

def get_profile_settings(
    profile,
    piano_like=False
):
    """
    Selects the annotation layout automatically.

    SIMPLE:
        Canon-like / spacious music.
        One clean row.

    NORMAL:
        Moderately dense music.
        Still one clean row.

    DENSE:
        Vivaldi / many 16th and 32nd notes.
        Keeps readable labels and allows a second row
        only when absolutely necessary.
    """

    if profile == "SIMPLE":

        settings = {
            "font_scale": 0.64,
            "outline_thickness": 5,

            "width_scale": 1.22,

            "label_gap": 52,

            # Canon: no up/down labels.
            "max_rows": 1,

            "row_step": 19,
            "first_row_offset": 25
        }

    elif profile == "NORMAL":

        settings = {
            "font_scale": 0.64,
            "outline_thickness": 5,

            "width_scale": 1.32,

            "label_gap": 54,

            # Still force one aligned row.
            "max_rows": 1,

            "row_step": 19,
            "first_row_offset": 25
        }

    else:

        settings = {
            # Same readable size.
            "font_scale": 0.64,

            "outline_thickness": 5,

            # Dense music gets more horizontal room first.
            "width_scale": 1.62,

            "label_gap": 64,

            # PRE-FINAL STABLE RULE:
            # keep every note name on one aligned row.
            "max_rows": 1,

            "row_step": 0,
            "first_row_offset": 25
        }

    # Piano/grand staff needs more vertical safety.
    if piano_like:

        settings["label_gap"] += 12

        settings["max_rows"] = 1

    return settings


# ============================================================
# ANALYZE WHOLE SHEET
# ============================================================

def analyze_sheet_layout(
    image,
    recognized_notes
):
    """
    Analyzes every staff separately.

    The global width expansion uses the densest
    requirement found anywhere on the page.
    """

    image_height, image_width = (
        image.shape[:2]
    )

    grouped = group_notes_by_staff(
        recognized_notes
    )

    piano_like = (
        detect_piano_like_score(
            recognized_notes
        )
    )

    staff_profiles = {}

    requested_width_scales = []

    for (
        staff_number,
        notes
    ) in grouped.items():

        density_info = (
            analyze_staff_density(
                notes=
                    notes,

                image_width=
                    image_width
            )
        )

        settings = (
            get_profile_settings(
                profile=
                    density_info[
                        "profile"
                    ],

                piano_like=
                    piano_like
            )
        )

        staff_profiles[
            staff_number
        ] = {

            "density":
                density_info,

            "settings":
                settings
        }

        requested_width_scales.append(
            settings[
                "width_scale"
            ]
        )

    if requested_width_scales:

        global_width_scale = max(
            requested_width_scales
        )

    else:

        global_width_scale = 1.30


    # ========================================================
    # EXTRA WIDTH FOR DENSE LABEL SPACING
    # ========================================================
    # Keep the readable Cavatina-sized labels. If neighboring
    # labels would collide, widen the output sheet instead of
    # shrinking the font.

    grouped_for_width = group_notes_by_staff(
        recognized_notes
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_thickness = 1

    target_font_scale = 0.72

    required_width_scale = 1.0

    for (
        staff_number,
        staff_notes
    ) in grouped_for_width.items():

        sorted_notes = sorted(
            staff_notes,
            key=lambda note:
                float(
                    note.get(
                        "center_x",
                        0
                    )
                )
        )

        for index in range(
            len(sorted_notes) - 1
        ):

            left_note = sorted_notes[
                index
            ]

            right_note = sorted_notes[
                index + 1
            ]

            left_label = str(
                left_note.get(
                    "final_pitch",
                    left_note.get(
                        "pitch",
                        "Unknown"
                    )
                )
            )

            right_label = str(
                right_note.get(
                    "final_pitch",
                    right_note.get(
                        "pitch",
                        "Unknown"
                    )
                )
            )

            (
                left_width,
                _
            ), _ = cv2.getTextSize(
                left_label,
                font,
                target_font_scale,
                text_thickness
            )

            (
                right_width,
                _
            ), _ = cv2.getTextSize(
                right_label,
                font,
                target_font_scale,
                text_thickness
            )

            note_distance = (
                float(
                    right_note.get(
                        "center_x",
                        0
                    )
                )
                -
                float(
                    left_note.get(
                        "center_x",
                        0
                    )
                )
            )

            if note_distance <= 0:

                continue

            required_distance = (
                left_width / 2.0
                +
                right_width / 2.0
                +
                6
            )

            pair_scale = (
                required_distance
                /
                note_distance
            )

            # A single unusually close detection should not
            # stretch the whole page excessively.
            pair_scale = float(
                clamp(
                    pair_scale,
                    1.0,
                    1.75
                )
            )

            required_width_scale = max(
                required_width_scale,
                pair_scale
            )

    # Small safety margin around labels.
    required_width_scale *= 1.03

    global_width_scale = max(
        global_width_scale,
        required_width_scale
    )

    # Keep horizontal scrolling available, but prevent the
    # result from becoming unnecessarily huge.
    global_width_scale = float(
        clamp(
            global_width_scale,
            1.0,
            1.80
        )
    )

    profiles_found = [
        staff_profiles[
            staff_number
        ][
            "density"
        ][
            "profile"
        ]
        for staff_number
        in staff_profiles
    ]

    if (
        "DENSE"
        in profiles_found
    ):

        sheet_profile = (
            "Dense / Automatic"
        )

    elif (
        "NORMAL"
        in profiles_found
    ):

        sheet_profile = (
            "Normal / Automatic"
        )

    else:

        sheet_profile = (
            "Simple / Canon-like"
        )

    if piano_like:

        sheet_profile += (
            " + Piano"
        )

    return {

        "piano_like":
            piano_like,

        "staff_profiles":
            staff_profiles,

        "global_width_scale":
            global_width_scale,

        "sheet_profile":
            sheet_profile
    }

# ============================================================
# CREATE SELF-ADJUSTING LAYOUT
# ============================================================

def create_self_adjusting_layout(
    image,
    recognized_notes,
    analysis
):
    """
    Creates white label strips AFTER each staff.

    Each staff receives a different amount of
    space according to its own density/profile.

    This keeps note labels away from ledger lines,
    stems, beams, and the following staff.
    """

    original_height, original_width = (
        image.shape[:2]
    )

    geometry = get_staff_geometry(
        recognized_notes
    )

    if not geometry:

        raise ValueError(
            "Could not determine "
            "staff geometry."
        )

    width_scale = (
        analysis[
            "global_width_scale"
        ]
    )

    expanded_width = int(
        round(
            original_width
            * width_scale
        )
    )

    horizontally_expanded = (
        cv2.resize(
            image,
            (
                expanded_width,
                original_height
            ),
            interpolation=
                cv2.INTER_CUBIC
        )
    )

    # ========================================================
    # DETERMINE SAFE CUTS
    # ========================================================

    cut_information = []

    total_label_space = 0

    for index, staff in enumerate(
        geometry
    ):

        staff_number = (
            staff[
                "staff_number"
            ]
        )

        profile_info = (
            analysis[
                "staff_profiles"
            ][
                staff_number
            ]
        )

        settings = (
            profile_info[
                "settings"
            ]
        )

        label_gap = int(
            settings[
                "label_gap"
            ]
        )

        total_label_space += (
            label_gap
        )

        # ----------------------------------------------------
        # NORMAL STAFF:
        # cut roughly halfway before next staff.
        # ----------------------------------------------------

        if index < (
            len(
                geometry
            ) - 1
        ):

            next_staff = (
                geometry[
                    index + 1
                ]
            )

            cut_y = int(
                round(
                    (
                        staff[
                            "music_bottom"
                        ]
                        +
                        next_staff[
                            "music_top"
                        ]
                    )
                    / 2.0
                )
            )

            cut_y = max(
                int(
                    staff[
                        "music_bottom"
                    ]
                ),
                cut_y
            )

            cut_y = min(
                cut_y,
                int(
                    next_staff[
                        "music_top"
                    ]
                )
            )

        # ----------------------------------------------------
        # LAST STAFF
        # ----------------------------------------------------

        else:

            cut_y = int(
                round(
                    staff[
                        "music_bottom"
                    ]
                    + 10
                )
            )

            cut_y = min(
                cut_y,
                original_height
            )

        cut_information.append({

            "staff_number":
                staff_number,

            "cut_y":
                cut_y,

            "label_gap":
                label_gap,

            "music_bottom":
                staff[
                    "music_bottom"
                ]
        })

    # ========================================================
    # CREATE OUTPUT CANVAS
    # ========================================================

    output_height = (
        original_height
        +
        total_label_space
    )

    canvas = np.full(
        (
            output_height,
            expanded_width,
            3
        ),
        255,
        dtype=np.uint8
    )

    source_y = 0
    output_y = 0

    cumulative_offset = 0

    staff_y_offsets = {}

    label_areas = {}

    # ========================================================
    # COPY SHEET AND INSERT STAFF-SPECIFIC WHITE AREAS
    # ========================================================

    for cut_info in cut_information:

        staff_number = (
            cut_info[
                "staff_number"
            ]
        )

        cut_y = (
            cut_info[
                "cut_y"
            ]
        )

        label_gap = (
            cut_info[
                "label_gap"
            ]
        )

        section_height = (
            cut_y
            -
            source_y
        )

        if section_height > 0:

            canvas[
                output_y:
                output_y
                + section_height,
                :
            ] = (
                horizontally_expanded[
                    source_y:
                    cut_y,
                    :
                ]
            )

            output_y += (
                section_height
            )

        # Offset affecting THIS staff.
        staff_y_offsets[
            staff_number
        ] = (
            cumulative_offset
        )

        label_start = (
            output_y
        )

        label_end = (
            label_start
            +
            label_gap
        )

        label_areas[
            staff_number
        ] = {

            "y1":
                label_start,

            "y2":
                label_end
        }

        output_y += (
            label_gap
        )

        cumulative_offset += (
            label_gap
        )

        source_y = (
            cut_y
        )

    # ========================================================
    # COPY REMAINDER
    # ========================================================

    remaining_height = (
        original_height
        -
        source_y
    )

    if remaining_height > 0:

        canvas[
            output_y:
            output_y
            + remaining_height,
            :
        ] = (
            horizontally_expanded[
                source_y:
                original_height,
                :
            ]
        )

    # ========================================================
    # TRANSFORM NOTE COORDINATES
    # ========================================================

    transformed_notes = []

    for original_note in recognized_notes:

        note = copy.deepcopy(
            original_note
        )

        staff_number = int(
            note.get(
                "staff_number",
                0
            )
        )

        y_offset = (
            staff_y_offsets.get(
                staff_number,
                0
            )
        )

        # ----------------------------------------------------
        # PRESERVE ORIGINAL COORDINATES
        # ----------------------------------------------------

        note[
            "source_x1"
        ] = float(
            original_note.get(
                "x1",
                0
            )
        )

        note[
            "source_y1"
        ] = float(
            original_note.get(
                "y1",
                0
            )
        )

        note[
            "source_x2"
        ] = float(
            original_note.get(
                "x2",
                0
            )
        )

        note[
            "source_y2"
        ] = float(
            original_note.get(
                "y2",
                0
            )
        )

        note[
            "source_center_x"
        ] = float(
            original_note.get(
                "center_x",
                0
            )
        )

        note[
            "source_center_y"
        ] = float(
            original_note.get(
                "center_y",
                0
            )
        )

        # ----------------------------------------------------
        # DISPLAY COORDINATES
        # ----------------------------------------------------

        note["x1"] = (
            float(
                original_note.get(
                    "x1",
                    0
                )
            )
            *
            width_scale
        )

        note["x2"] = (
            float(
                original_note.get(
                    "x2",
                    0
                )
            )
            *
            width_scale
        )

        note["center_x"] = (
            float(
                original_note.get(
                    "center_x",
                    0
                )
            )
            *
            width_scale
        )

        note["y1"] = (
            float(
                original_note.get(
                    "y1",
                    0
                )
            )
            +
            y_offset
        )

        note["y2"] = (
            float(
                original_note.get(
                    "y2",
                    0
                )
            )
            +
            y_offset
        )

        note["center_y"] = (
            float(
                original_note.get(
                    "center_y",
                    0
                )
            )
            +
            y_offset
        )

        if note.get(
            "staff_lines"
        ):

            note[
                "staff_lines"
            ] = [

                float(line)
                +
                y_offset

                for line
                in note[
                    "staff_lines"
                ]
            ]

        transformed_notes.append(
            note
        )

    return {

        "canvas":
            canvas,

        "notes":
            transformed_notes,

        "label_areas":
            label_areas,

        "width_scale":
            width_scale,

        "output_width":
            expanded_width,

        "output_height":
            output_height
    }



# ============================================================
# INTERACTIVE CHORD DETECTION
# ============================================================

def detect_chord_groups(
    transformed_notes
):
    """
    Detect 2-4 note chords for the interactive result page.

    IMPORTANT:
    - This does NOT change pitch recognition.
    - This does NOT change Canon/Vivaldi/Minuet layout geometry.
    - It only groups notes that visually occupy the same chord
      position on the same staff.
    - Confirmed chord members do not receive normal red labels.
      Their pitches are instead shown in the chord popup.

    Returned chord coordinates use FINAL annotated-image space,
    so result.html can place an invisible clickable hotspot over
    the chord.
    """

    if not transformed_notes:

        return []

    # Reset temporary flags.
    for note in transformed_notes:

        note[
            "_is_chord_member"
        ] = False

        note[
            "_chord_id"
        ] = None

    grouped = group_notes_by_staff(
        transformed_notes
    )

    chords = []

    chord_counter = 1

    for (
        staff_number,
        staff_notes
    ) in grouped.items():

        if len(
            staff_notes
        ) < 2:

            continue

        # ----------------------------------------------------
        # ESTIMATE TYPICAL NOTEHEAD SIZE ON THIS STAFF
        # ----------------------------------------------------

        note_widths = []

        note_heights = []

        for note in staff_notes:

            width = abs(
                float(
                    note.get(
                        "x2",
                        0
                    )
                )
                -
                float(
                    note.get(
                        "x1",
                        0
                    )
                )
            )

            height = abs(
                float(
                    note.get(
                        "y2",
                        0
                    )
                )
                -
                float(
                    note.get(
                        "y1",
                        0
                    )
                )
            )

            if width > 0:

                note_widths.append(
                    width
                )

            if height > 0:

                note_heights.append(
                    height
                )

        if note_widths:

            median_width = float(
                statistics.median(
                    note_widths
                )
            )

        else:

            median_width = 10.0

        if note_heights:

            median_height = float(
                statistics.median(
                    note_heights
                )
            )

        else:

            median_height = 8.0

        # Chord noteheads are nearly vertically aligned.
        # Seconds can be offset horizontally, so we allow up to
        # roughly one notehead width.
        x_threshold = max(
            5.0,
            min(
                18.0,
                median_width * 0.90
            )
        )

        minimum_vertical_gap = max(
            2.5,
            median_height * 0.20
        )

        notes_by_x = sorted(
            staff_notes,
            key=lambda note:
                float(
                    note.get(
                        "center_x",
                        0
                    )
                )
        )

        used_indices = set()

        # ----------------------------------------------------
        # BUILD SMALL X-CLUSTERS
        # ----------------------------------------------------

        for index, seed in enumerate(
            notes_by_x
        ):

            if index in used_indices:

                continue

            seed_x = float(
                seed.get(
                    "center_x",
                    0
                )
            )

            candidate_indices = [
                index
            ]

            for other_index in range(
                index + 1,
                len(
                    notes_by_x
                )
            ):

                if other_index in used_indices:

                    continue

                other = notes_by_x[
                    other_index
                ]

                other_x = float(
                    other.get(
                        "center_x",
                        0
                    )
                )

                if (
                    other_x
                    -
                    seed_x
                ) > x_threshold:

                    break

                # Accept if centers are close OR notehead boxes overlap.
                seed_x1 = float(
                    seed.get(
                        "x1",
                        seed_x
                    )
                )

                seed_x2 = float(
                    seed.get(
                        "x2",
                        seed_x
                    )
                )

                other_x1 = float(
                    other.get(
                        "x1",
                        other_x
                    )
                )

                other_x2 = float(
                    other.get(
                        "x2",
                        other_x
                    )
                )

                horizontal_overlap = (
                    min(
                        seed_x2,
                        other_x2
                    )
                    -
                    max(
                        seed_x1,
                        other_x1
                    )
                )

                if (
                    abs(
                        other_x
                        -
                        seed_x
                    )
                    <=
                    x_threshold
                    or
                    horizontal_overlap > 0
                ):

                    candidate_indices.append(
                        other_index
                    )

            # Current thesis interaction scope:
            # popup for chords of 2-4 notes.
            if (
                len(
                    candidate_indices
                )
                <
                2
                or
                len(
                    candidate_indices
                )
                >
                4
            ):

                continue

            candidates = [
                notes_by_x[
                    candidate_index
                ]
                for candidate_index
                in candidate_indices
            ]

            # ------------------------------------------------
            # REJECT DUPLICATE DETECTIONS
            # ------------------------------------------------

            ordered_by_y = sorted(
                candidates,
                key=lambda note:
                    float(
                        note.get(
                            "center_y",
                            0
                        )
                    )
            )

            y_values = [
                float(
                    note.get(
                        "center_y",
                        0
                    )
                )
                for note
                in ordered_by_y
            ]

            vertical_gaps = [
                y_values[
                    gap_index + 1
                ]
                -
                y_values[
                    gap_index
                ]
                for gap_index
                in range(
                    len(
                        y_values
                    ) - 1
                )
            ]

            if not vertical_gaps:

                continue

            if min(
                vertical_gaps
            ) < minimum_vertical_gap:

                continue

            # ------------------------------------------------
            # CREATE CHORD OBJECT
            # ------------------------------------------------

            chord_id = (
                f"chord_"
                f"{chord_counter}"
            )

            chord_counter += 1

            pitches = [
                str(
                    note.get(
                        "final_pitch",
                        note.get(
                            "pitch",
                            "Unknown"
                        )
                    )
                )
                for note
                in ordered_by_y
            ]

            x1 = min(
                float(
                    note.get(
                        "x1",
                        0
                    )
                )
                for note
                in candidates
            )

            y1 = min(
                float(
                    note.get(
                        "y1",
                        0
                    )
                )
                for note
                in candidates
            )

            x2 = max(
                float(
                    note.get(
                        "x2",
                        0
                    )
                )
                for note
                in candidates
            )

            y2 = max(
                float(
                    note.get(
                        "y2",
                        0
                    )
                )
                for note
                in candidates
            )

            center_x = float(
                np.mean(
                    [
                        float(
                            note.get(
                                "center_x",
                                0
                            )
                        )
                        for note
                        in candidates
                    ]
                )
            )

            center_y = float(
                np.mean(
                    [
                        float(
                            note.get(
                                "center_y",
                                0
                            )
                        )
                        for note
                        in candidates
                    ]
                )
            )

            hotspot_pad_x = max(
                10.0,
                median_width * 0.70
            )

            hotspot_pad_y = max(
                10.0,
                median_height * 0.80
            )

            chord = {

                "id":
                    chord_id,

                "type":
                    "chord",

                "staff_number":
                    int(
                        staff_number
                    ),

                "note_count":
                    len(
                        candidates
                    ),

                "pitches":
                    pitches,

                "bbox": [
                    float(
                        x1
                    ),
                    float(
                        y1
                    ),
                    float(
                        x2
                    ),
                    float(
                        y2
                    )
                ],

                "center_x":
                    center_x,

                "center_y":
                    center_y,

                "hotspot_bbox": [
                    max(
                        0.0,
                        x1
                        -
                        hotspot_pad_x
                    ),
                    max(
                        0.0,
                        y1
                        -
                        hotspot_pad_y
                    ),
                    x2
                    +
                    hotspot_pad_x,
                    y2
                    +
                    hotspot_pad_y
                ]
            }

            chords.append(
                chord
            )

            for candidate_index in candidate_indices:

                used_indices.add(
                    candidate_index
                )

                member = notes_by_x[
                    candidate_index
                ]

                member[
                    "_is_chord_member"
                ] = True

                member[
                    "_chord_id"
                ] = chord_id

    return chords


# ============================================================
# ACTUAL ROW PLACEMENT
# ============================================================

def calculate_visual_font_scale(
    staff_notes,
    settings
):
    """
    Automatically chooses the red note-name font size
    according to the visual scale of the uploaded sheet.

    IMPORTANT:
    Different sheets may receive different OpenCV font_scale
    values, but the resulting labels should look consistently
    sized relative to the musical staff.

    Example:
        small notation  -> smaller raw font_scale
        large notation  -> larger raw font_scale

    This is NOT a Cavatina-specific adjustment.
    """

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_thickness = 1

    # ========================================================
    # GET STAFF SPACING VALUES
    # ========================================================

    spacing_values = []

    for note in staff_notes:

        staff_lines = note.get(
            "staff_lines",
            []
        )

        if (
            staff_lines
            and
            len(staff_lines) >= 5
        ):

            sorted_lines = sorted(
                float(line)
                for line in staff_lines
            )

            gaps = [
                sorted_lines[index + 1]
                -
                sorted_lines[index]

                for index in range(
                    len(sorted_lines) - 1
                )
            ]

            valid_gaps = [
                gap
                for gap in gaps
                if gap > 0
            ]

            if valid_gaps:

                spacing_values.append(
                    float(
                        statistics.median(
                            valid_gaps
                        )
                    )
                )

    # ========================================================
    # FALLBACK
    # ========================================================

    if not spacing_values:

        return float(
            settings.get(
                "font_scale",
                0.64
            )
        )

    representative_spacing = float(
        statistics.median(
            spacing_values
        )
    )

    print(
    "   Representative staff spacing:",
    round(
        representative_spacing,
        3
         )
    ) 

    # ========================================================
    # TARGET VISUAL SIZE
    # ========================================================
    #
    # The text height should remain proportional to the
    # sheet's staff spacing.
    #
    # This is what allows:
    #
    # Canon       -> maybe 0.40
    # Vivaldi     -> maybe 0.38
    # Cavatina    -> maybe 0.55
    #
    # while looking approximately the SAME visual size.
    # ========================================================

    TARGET_LABEL_TO_STAFF_RATIO = 1.55

    target_text_height = (
        representative_spacing
        *
        TARGET_LABEL_TO_STAFF_RATIO
    )

    # Measure a normal MusAid pitch label at font scale 1.0.
    (
        _,
        reference_text_height
    ), _ = cv2.getTextSize(
        "C4",
        font,
        1.0,
        text_thickness
    )

    reference_text_height = max(
        1,
        reference_text_height
    )

    calculated_scale = (
        target_text_height
        /
        reference_text_height
    )

    # ========================================================
    # SAFETY LIMITS
    # ========================================================
    #
    # These are NOT fixed sheet sizes.
    # They only prevent absurdly tiny or huge text.
    # ========================================================

    calculated_scale = float(
        clamp(
            calculated_scale,
            0.38,
            0.72
        )
    )

    return calculated_scale


def calculate_staff_fit_font_scale(
    staff_notes,
    image_width,
    base_font_scale
):
    """
    Returns the largest font scale that can fit this staff's visible
    note-name labels on one row without neighboring labels overlapping.

    This uses the SAME spacing logic as place_staff_labels(), but it
    does not draw anything.

    The result is used page-wide so every staff on the same uploaded
    sheet receives ONE consistent automatic label size.
    """

    if not staff_notes:
        return float(base_font_scale)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_thickness = 1
    horizontal_gap = 7

    # Chord members do not receive normal red labels.
    label_notes = [
        note
        for note in staff_notes
        if not note.get(
            "_is_chord_member",
            False
        )
    ]

    sorted_notes = sorted(
        label_notes,
        key=lambda note:
            float(
                note.get(
                    "center_x",
                    0
                )
            )
    )

    if not sorted_notes:
        return float(base_font_scale)

    label_metrics = []

    for note in sorted_notes:

        label = drawable_label(
            note.get(
                "final_pitch",
                note.get(
                    "pitch",
                    "Unknown"
                )
            )
        )

        (
            width_at_one,
            _
        ), _ = cv2.getTextSize(
            label,
            font,
            1.0,
            text_thickness
        )

        label_metrics.append({
            "note_x":
                float(
                    note.get(
                        "center_x",
                        0
                    )
                ),

            "width_at_one":
                max(
                    1,
                    width_at_one
                )
        })

    allowed_scale = float(
        base_font_scale
    )

    # Neighboring-label spacing limit.
    for index in range(
        len(label_metrics) - 1
    ):

        left = label_metrics[
            index
        ]

        right = label_metrics[
            index + 1
        ]

        center_distance = (
            right[
                "note_x"
            ]
            -
            left[
                "note_x"
            ]
        )

        combined_half_width_at_one = (
            left[
                "width_at_one"
            ]
            +
            right[
                "width_at_one"
            ]
        ) / 2.0

        if (
            center_distance > 0
            and
            combined_half_width_at_one > 0
        ):

            pair_scale = (
                center_distance
                -
                horizontal_gap
            ) / combined_half_width_at_one

            allowed_scale = min(
                allowed_scale,
                pair_scale
            )

    # Left / right image-edge limits.
    first = label_metrics[0]
    last = label_metrics[-1]

    left_space = max(
        1.0,
        first[
            "note_x"
        ] - 2.0
    )

    left_scale = (
        2.0
        *
        left_space
        /
        first[
            "width_at_one"
        ]
    )

    right_space = max(
        1.0,
        image_width
        -
        2.0
        -
        last[
            "note_x"
        ]
    )

    right_scale = (
        2.0
        *
        right_space
        /
        last[
            "width_at_one"
        ]
    )

    allowed_scale = min(
        allowed_scale,
        left_scale,
        right_scale
    )

    return float(
        allowed_scale
    )


def place_staff_labels(
    annotated,
    staff_notes,
    label_area,
    settings,
    visual_font_scale=None

):
    """
    PRE-FINAL ADAPTIVE LABEL PLACEMENT

    FINAL RULES:
    - ONE row only.
    - Every label on the same staff has the SAME Y coordinate.
    - Every label stays centered under its own note.
    - Font size automatically shrinks ONLY when the note spacing
      is too dense to fit the labels cleanly.
    - Spacious sheets such as Canon keep the larger font size.
    - Dense sheets such as Vivaldi get more horizontal width first,
      then only shrink text if still necessary.
    """

    if not staff_notes:

        return {
            "row_counts": {1: 0},
            "fallback": 0,
            "used_font_scale": float(
                settings.get(
                    "font_scale",
                    0.64
                )
            )
        }

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_thickness = 1

    base_font_scale = float(
        settings.get(
            "font_scale",
            0.64
        )
    )

    # Never make note names unreadably tiny.
    minimum_font_scale = 0.38

    outline_thickness = int(
        settings.get(
            "outline_thickness",
            5
        )
    )

    image_width = annotated.shape[1]

    area_y1 = int(
        label_area[
            "y1"
        ]
    )

    area_y2 = int(
        label_area[
            "y2"
        ]
    )

    # Chord members are intentionally removed from the normal
    # red label row. Their pitches are shown only when the chord
    # hotspot is clicked in result.html.
    label_notes = [
        note
        for note
        in staff_notes
        if not note.get(
            "_is_chord_member",
            False
        )
    ]

    sorted_notes = sorted(
        label_notes,
        key=lambda note:
            float(
                note.get(
                    "center_x",
                    0
                )
            )
    )

    # ========================================================
    # ONE FIXED BASELINE FOR THIS ENTIRE STAFF
    # ========================================================

    text_y = (
        area_y1
        +
        int(
            settings.get(
                "first_row_offset",
                25
            )
        )
    )

    text_y = min(
        text_y,
        area_y2 - 6
    )

    # ========================================================
    # COMPUTE THE LARGEST FONT SCALE THAT FITS THIS STAFF
    # ========================================================
    #
    # Text width is approximately proportional to font scale.
    # We measure each label once at scale=1.0 and calculate the
    # largest scale that lets neighboring labels fit without
    # overlapping while remaining centered under their notes.
    # ========================================================

    horizontal_gap = 7

    label_metrics = []

    for note in sorted_notes:

        label = drawable_label(
            note.get(
                "final_pitch",
                note.get(
                    "pitch",
                    "Unknown"
                )
            )
        )

        (
            width_at_one,
            height_at_one
        ), _ = cv2.getTextSize(
            label,
            font,
            1.0,
            text_thickness
        )

        note_x = float(
            note.get(
                "center_x",
                0
            )
        )

        label_metrics.append({
            "note":
                note,

            "label":
                label,

            "note_x":
                note_x,

            "width_at_one":
                max(
                    1,
                    width_at_one
                )
        })

    allowed_scale = (
        base_font_scale
    )

    # --------------------------------------------------------
    # PAIRWISE SPACING LIMIT
    # --------------------------------------------------------

    for index in range(
        len(
            label_metrics
        ) - 1
    ):

        left = (
            label_metrics[
                index
            ]
        )

        right = (
            label_metrics[
                index + 1
            ]
        )

        center_distance = (
            right[
                "note_x"
            ]
            -
            left[
                "note_x"
            ]
        )

        combined_half_width_at_one = (
            left[
                "width_at_one"
            ]
            +
            right[
                "width_at_one"
            ]
        ) / 2.0

        if combined_half_width_at_one > 0:

            pair_scale = (
                center_distance
                -
                horizontal_gap
            ) / combined_half_width_at_one

            allowed_scale = min(
                allowed_scale,
                pair_scale
            )

    # --------------------------------------------------------
    # LEFT / RIGHT PAGE EDGE LIMITS
    # --------------------------------------------------------

    if label_metrics:

        first = (
            label_metrics[0]
        )

        last = (
            label_metrics[-1]
        )

        left_space = max(
            1.0,
            first[
                "note_x"
            ] - 2.0
        )

        left_scale = (
            2.0
            *
            left_space
            /
            first[
                "width_at_one"
            ]
        )

        right_space = max(
            1.0,
            image_width
            -
            2.0
            -
            last[
                "note_x"
            ]
        )

        right_scale = (
            2.0
            *
            right_space
            /
            last[
                "width_at_one"
            ]
        )

        allowed_scale = min(
            allowed_scale,
            left_scale,
            right_scale
        )

        # ========================================================
    # USE PAGE-WIDE AUTOMATIC VISUAL SIZE
    # ========================================================

    # ========================================================
    # FINAL ADAPTIVE FONT SIZE
    # ========================================================
    #
    # visual_font_scale gives the preferred visual size for the
    # whole page (Canon / Vivaldi / Cavatina consistency).
    #
    # allowed_scale is the largest size that actually fits THIS
    # staff without neighboring labels colliding.
    #
    # Previously, when visual_font_scale was supplied, allowed_scale
    # was ignored completely. That is why dense camera-captured
    # sheets produced overlapping text such as "C#4D4E4".
    #
    # Keep the preferred page-wide size whenever it fits, but shrink
    # only the dense staff when necessary.
    # ========================================================

    if visual_font_scale is not None:

        preferred_scale = float(
            visual_font_scale
        )

    else:

        preferred_scale = float(
            base_font_scale
        )

    # The page-wide automatic scale has already been checked against
    # every staff before drawing. Therefore every staff on this sheet
    # should use the SAME preferred scale.
    #
    # Keep this final local safety check, but never silently shrink one
    # staff below the page-wide size. If an unexpected edge case occurs,
    # the page-wide calculation should be fixed instead.
    font_scale = float(
        preferred_scale
    )

    # IMPORTANT:
    # Everything below this point must be OUTSIDE the else block.

    fallback_count = 0

    # ========================================================
    # DRAW ALL LABELS AT THE SAME HEIGHT
    # ========================================================

    for item in label_metrics:

        (
            text_width,
            text_height
        ), _ = cv2.getTextSize(
            item[
                "label"
            ],
            font,
            font_scale,
            text_thickness
        )

        note_x = int(
            round(
                item[
                    "note_x"
                ]
            )
        )

        # EXACTLY center the label below its note.
        text_x = int(
            round(
                note_x
                -
                text_width / 2.0
            )
        )

        unclamped_x = (
            text_x
        )

        text_x = int(
            clamp(
                text_x,
                2,
                max(
                    2,
                    image_width
                    -
                    text_width
                    -
                    2
                )
            )
        )

        if text_x != unclamped_x:

            fallback_count += 1

        # White outline.
        cv2.putText(
            annotated,
            item[
                "label"
            ],
            (
                text_x,
                text_y
            ),
            font,
            font_scale,
            (
                255,
                255,
                255
            ),
            outline_thickness,
            cv2.LINE_AA
        )

        # Red note name.
        cv2.putText(
            annotated,
            item[
                "label"
            ],
            (
                text_x,
                text_y
            ),
            font,
            font_scale,
            (
                0,
                0,
                255
            ),
            text_thickness,
            cv2.LINE_AA
        )

    return {
        "row_counts": {
            1: len(
                label_metrics
            )
        },

        "fallback":
            fallback_count,

        "used_font_scale":
            round(
                font_scale,
                3
            )
    }


# ============================================================
# DRAW SELF-ADJUSTING ANNOTATIONS
# ============================================================

def draw_pitch_annotations(
    image_path,
    recognized_notes,
    source_type="upload"
):

    image = cv2.imread(
        image_path
    )

    if image is None:

        raise ValueError(
            "Could not read image."
        )

    # ========================================================
    # CLEAN DISPLAY COLORS
    # ========================================================
    #
    # Some uploaded sheet-music images contain yellow/gold
    # anti-aliasing or colored scan artifacts around staff lines,
    # slurs, text, and symbols. We only need black notation on a
    # neutral page for the result image.
    #
    # IMPORTANT:
    # This affects ONLY the displayed/annotated image.
    # YOLO detection already ran on the original upload before this.
    # The red MusAid labels are drawn AFTER this conversion.
    # ========================================================

    gray_display = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    image = cv2.cvtColor(
        gray_display,
        cv2.COLOR_GRAY2BGR
    )

    # ========================================================
    # FIRST ANALYSIS — DO NOT CHANGE CANON/SIMPLE BEHAVIOR
    # ========================================================

    initial_analysis = (
        analyze_sheet_layout(
            image=
                image,

            recognized_notes=
                recognized_notes
        )
    )

    # ========================================================
    # SOURCE-ISOLATED LAYOUT
    # ========================================================
    #
    # Normal uploads are now a PROTECTED path.
    # Camera captures have their own branch so future camera-only
    # fixes cannot change Canon / Vivaldi / Minuet upload behavior.
    # ========================================================

    if source_type == "camera":

        # CAMERA-ONLY BRANCH.
        # For now this mirrors the existing layout behavior.
        # Future camera fixes go ONLY inside this branch.

        if (
            initial_analysis[
                "sheet_profile"
            ].startswith(
                "Dense"
            )
        ):

            layout_notes = (
                prepare_dense_layout_notes(
                    image=
                        image,

                    recognized_notes=
                        recognized_notes
                )
            )

            analysis = (
                analyze_sheet_layout(
                    image=
                        image,

                    recognized_notes=
                        layout_notes
                )
            )

        else:

            layout_notes = (
                recognized_notes
            )

            analysis = (
                initial_analysis
            )

        print(
            "   📷 Camera-specific layout path active."
        )

    else:

        # PROTECTED NORMAL-UPLOAD BRANCH.
        # Do not edit this branch during camera experiments.

        if (
            initial_analysis[
                "sheet_profile"
            ].startswith(
                "Dense"
            )
        ):

            layout_notes = (
                prepare_dense_layout_notes(
                    image=
                        image,

                    recognized_notes=
                        recognized_notes
                )
            )

            analysis = (
                analyze_sheet_layout(
                    image=
                        image,

                    recognized_notes=
                        layout_notes
                )
            )

        else:

            layout_notes = (
                recognized_notes
            )

            analysis = (
                initial_analysis
            )

        print(
            "   🛡️ Protected normal-upload layout path active."
        )

    # ========================================================
    # BUILD SELF-ADJUSTED DISPLAY
    # ========================================================

    layout = (
        create_self_adjusting_layout(
            image=
                image,

            recognized_notes=
                layout_notes,

            analysis=
                analysis
        )
    )

    annotated = (
        layout[
            "canvas"
        ]
    )

    # ========================================================
    # FINAL BASE-IMAGE COLOR CLEANUP
    # ========================================================
    #
    # Do this AFTER the adaptive layout has created/resized the
    # sheet, but BEFORE MusAid draws the red note names.
    #
    # This guarantees that any yellow/gold tint still present in
    # the final canvas is removed, while the red labels added below
    # remain red.
    # ========================================================

    annotated_gray = cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2GRAY
    )

    annotated = cv2.cvtColor(
        annotated_gray,
        cv2.COLOR_GRAY2BGR
    )

    print(
        "   ✅ Final display canvas converted "
        "to neutral grayscale."
    )

    transformed_notes = (
        layout[
            "notes"
        ]
    )

    label_areas = (
        layout[
            "label_areas"
        ]
    )

    # ========================================================
    # INTERACTIVE CHORD GROUPING
    # ========================================================
    #
    # Do this only after the final layout coordinates exist.
    # This means clickable hotspots line up with the final PNG.
    # ========================================================

    chords = detect_chord_groups(
        transformed_notes
    )

    print(
        "   Interactive chords detected:",
        len(
            chords
        )
    )

    grouped = group_notes_by_staff(
        transformed_notes
    )

    placement_summary = {}
    # ========================================================
    # AUTOMATIC VISUAL NOTE-LABEL SIZE
    # ========================================================

    visual_scale_candidates = []

    for (
        staff_number,
        staff_notes
    ) in grouped.items():

        profile_info = (
            analysis[
                "staff_profiles"
            ][
                staff_number
            ]
        )

        staff_settings = (
            profile_info[
                "settings"
            ]
        )

        candidate_scale = (
            calculate_visual_font_scale(
                staff_notes=
                    staff_notes,

                settings=
                    staff_settings
            )
        )

        visual_scale_candidates.append(
            candidate_scale
        )

    if visual_scale_candidates:

        page_visual_font_scale = float(
            statistics.median(
                visual_scale_candidates
            )
        )

    else:

        page_visual_font_scale = 0.64

    page_visual_font_scale = float(
        clamp(
            page_visual_font_scale,
            0.38,
            0.72
        )
    )

    # ========================================================
    # PAGE-WIDE CONSISTENT FONT SIZE
    # ========================================================
    #
    # page_visual_font_scale above is the preferred size based on the
    # sheet's staff spacing.
    #
    # Now check every staff's actual horizontal label spacing and choose
    # ONE shared size that fits the entire page. This prevents one staff
    # from being 0.60 while another drops to 0.38.
    #
    # Different uploads are still free to choose different sizes:
    #     Czardas may settle around 0.38
    #     Canon may settle around 0.50-0.55
    #     another score may choose something else.
    #
    # But within one result page, all normal red note names use the same
    # automatic size.
    # ========================================================

    page_fit_limits = []

    for (
        fit_staff_number,
        fit_staff_notes
    ) in grouped.items():

        fit_profile_info = (
            analysis[
                "staff_profiles"
            ][
                fit_staff_number
            ]
        )

        fit_settings = (
            fit_profile_info[
                "settings"
            ]
        )

        fit_limit = (
            calculate_staff_fit_font_scale(
                staff_notes=
                    fit_staff_notes,

                image_width=
                    annotated.shape[1],

                base_font_scale=
                    page_visual_font_scale
            )
        )

        page_fit_limits.append(
            fit_limit
        )

    if page_fit_limits:

        shared_fit_limit = min(
            page_fit_limits
        )

        # ====================================================
        # READABILITY-PRESERVING PAGE-WIDE FLOOR
        # ====================================================
        #
        # Keep ONE uniform font size across the whole sheet,
        # but do not let one extremely dense staff force the
        # entire page down to tiny text.
        #
        # The preferred page size is still calculated
        # automatically from the uploaded sheet.
        #
        # Example:
        #     preferred 0.60 -> floor about 0.48
        #     preferred 0.55 -> floor about 0.44
        #     preferred 0.48 -> floor about 0.38
        #
        # This keeps Canon/Vivaldi/Minuet-style readability
        # while still allowing denser pages such as Czardas
        # to shrink a little when necessary.
        readable_page_floor = (
            page_visual_font_scale
            *
            0.80
        )

        readable_page_floor = float(
            clamp(
                readable_page_floor,
                0.38,
                page_visual_font_scale
            )
        )

        page_visual_font_scale = float(
            clamp(
                max(
                    shared_fit_limit,
                    readable_page_floor
                ),
                readable_page_floor,
                page_visual_font_scale
            )
        )

    print(
        "   Automatic page-wide label scale:",
        round(
            page_visual_font_scale,
            3
        )
    )

    # ========================================================
    # DRAW EACH STAFF WITH ITS OWN PROFILE
    # ========================================================

    for (
        staff_number,
        staff_notes
    ) in grouped.items():

        profile_info = (
            analysis[
                "staff_profiles"
            ][
                staff_number
            ]
        )

        settings = (
            profile_info[
                "settings"
            ]
        )

        area = (
            label_areas[
                staff_number
            ]
        )

        placement = (
            place_staff_labels(
                annotated=
                    annotated,

                staff_notes=
                    staff_notes,

                label_area=
                    area,

                settings=
                    settings,

                visual_font_scale=
                    page_visual_font_scale
            )
        )

        placement_summary[
            staff_number
        ] = {

            "profile":
                profile_info[
                    "density"
                ][
                    "profile"
                ],

            "font_scale":
                settings[
                    "font_scale"
                ],

            "max_rows":
                settings[
                    "max_rows"
                ],

            "label_gap":
                settings[
                    "label_gap"
                ],

            "note_count":
                profile_info[
                    "density"
                ][
                    "note_count"
                ],

            "median_gap":
                round(
                    profile_info[
                        "density"
                    ][
                        "median_gap"
                    ],
                    2
                ),

            "row_counts":
                placement[
                    "row_counts"
                ],

            "fallback":
                placement[
                    "fallback"
                ],

            "used_font_scale":
                placement.get(
                    "used_font_scale",
                    settings[
                        "font_scale"
                    ]
                )
        }

    # ========================================================
    # SAVE IMAGE
    # ========================================================

    # ========================================================
    # ALWAYS SAVE ANNOTATED RESULT AS PNG
    # ========================================================
    #
    # Do NOT reuse the uploaded file extension here.
    #
    # GIF output can quantize the image into a limited color
    # palette and turn neutral gray anti-aliasing into yellow/gold
    # artifacts. PNG preserves the cleaned grayscale sheet and
    # the red MusAid labels exactly.
    # ========================================================

    source_basename = os.path.basename(
        image_path
    )

    source_stem = os.path.splitext(
        source_basename
    )[0]

    output_filename = (
        "annotated_"
        +
        source_stem
        +
        ".png"
    )

    output_path = os.path.join(
        app.config[
            "OUTPUT_FOLDER"
        ],
        output_filename
    )

    saved = cv2.imwrite(
        output_path,
        annotated
    )

    if not saved:

        raise RuntimeError(
            "Could not save "
            "annotated image."
        )

    # ========================================================
    # TERMINAL REPORT
    # ========================================================

    print()

    print(
        "   AUTOMATIC SHEET "
        "LAYOUT ANALYSIS"
    )

    print(
        "   "
        + "=" * 60
    )

    print(
        "   Sheet profile:",
        analysis[
            "sheet_profile"
        ]
    )

    print(
        "   Piano-like:",
        analysis[
            "piano_like"
        ]
    )

    print(
        "   Global width scale:",
        analysis[
            "global_width_scale"
        ]
    )

    for staff_number in sorted(
        placement_summary
    ):

        info = (
            placement_summary[
                staff_number
            ]
        )

        print()

        print(
            f"   Staff "
            f"{staff_number}"
        )

        print(
            f"      Profile: "
            f"{info['profile']}"
        )

        print(
            f"      Notes: "
            f"{info['note_count']}"
        )

        print(
            f"      Median note gap: "
            f"{info['median_gap']}"
        )

        print(
            f"      Base font scale: "
            f"{info['font_scale']}"
        )

        print(
            f"      Used font scale: "
            f"{info.get('used_font_scale', info['font_scale'])}"
        )

        print(
            f"      Label gap: "
            f"{info['label_gap']} px"
        )

        print(
            f"      Max rows: "
            f"{info['max_rows']}"
        )

        print(
            f"      Used rows: "
            f"{info['row_counts']}"
        )

        print(
            f"      Fallbacks: "
            f"{info['fallback']}"
        )

    print()

    print(
        f"   ✅ Annotated image saved: "
        f"{output_path}"
    )

    # ========================================================
    # RESTORE ORIGINAL MUSICAL STAFF NUMBERS
    # ========================================================

    for note in transformed_notes:

        if (
            "_original_staff_number"
            in note
        ):

            note[
                "staff_number"
            ] = int(
                note[
                    "_original_staff_number"
                ]
            )

    return {

        "filename":
            output_filename,

        "notes":
            transformed_notes,

        "sheet_profile":
            analysis[
                "sheet_profile"
            ],

        "layout_analysis":
            placement_summary,

        "chords":
            chords
    }

    # ============================================================
# SAVE JSON
# ============================================================

def save_result_json(
    image_path,
    web_notes,
    chords,
    detection_result,
    group_result,
    key_signature_text,
    accidental_summary,
    sheet_profile
):

    base_filename = (
        os.path.splitext(
            os.path.basename(
                image_path
            )
        )[0]
    )

    json_filename = (
        f"result_"
        f"{base_filename}.json"
    )

    json_path = os.path.join(
        app.config[
            "OUTPUT_FOLDER"
        ],
        json_filename
    )

    json_data = {

        "source_image":
            os.path.basename(
                image_path
            ),

        "recognized_notes":
            len(
                web_notes
            ),

        "total_symbol_detections":
            detection_result[
                "detection_count"
            ],

        "staff_count":
            group_result[
                "retained_staff_count"
            ],

        "key_signature":
            key_signature_text,

        "written_accidentals":
            accidental_summary,

        "automatic_layout_profile":
            sheet_profile,

        "notes":
            web_notes,

        "chords":
            chords
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as json_file:

        json.dump(
            json_data,
            json_file,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"   ✅ JSON saved: "
        f"{json_path}"
    )

    return json_filename


# ============================================================
# MUSAID RECOGNITION PIPELINE
# ============================================================

def process_sheet_music(
    image_path,
    source_type="upload",
    model_key=None
):

    if model_key is None:

        model_key = default_model_key()

    model = get_model(
        model_key
    )

    print()

    print(
        "=" * 60
    )

    print(
        "MUSAID WEB RECOGNITION"
    )

    print(
        "=" * 60
    )

    if model is None:

        return {

            "success":
                False,

            "error":
                "YOLO model is not loaded.",

            "detections":
                [],

            "notes":
                [],

            "total_detections":
                0,

            "recognized_notes":
                0
        }

    try:

        # ====================================================
        # STEP 1
        # SYMBOL DETECTION
        # ====================================================

        print(
            "1. Detecting musical symbols..."
        )

        detection_result = (
            detect_symbols(
                image_path=
                    image_path,

                model=
                    model
            )
        )

        print(
            "   Total detections:",
            detection_result[
                "detection_count"
            ]
        )

        # ====================================================
        # TEMP DEBUG - RAW SYMBOLS NEAR FIRST MINUET CHORD
        # ====================================================
        print()
        print("=" * 60)
        print("DEBUG: RAW SYMBOLS NEAR X=156")
        print("=" * 60)

        raw_detections = detection_result.get(
            "detections",
            []
        )

        nearby_raw = []

        for detection in raw_detections:

            center_x = float(
                detection.get(
                    "center_x",
                    0
                )
            )

            center_y = float(
                detection.get(
                    "center_y",
                    0
                )
            )

            if (
                140 <= center_x <= 172
                and
                220 <= center_y <= 270
            ):
                nearby_raw.append(
                    detection
                )

        nearby_raw.sort(
            key=lambda item: (
                float(
                    item.get(
                        "center_y",
                        0
                    )
                ),
                float(
                    item.get(
                        "center_x",
                        0
                    )
                )
            )
        )

        print(
            "Raw detections in region:",
            len(
                nearby_raw
            )
        )

        for index, detection in enumerate(
            nearby_raw,
            start=1
        ):
            print(
                f"   {index}. "
                f"{detection.get('class_name')} | "
                f"conf={float(detection.get('confidence', 0)):.3f} | "
                f"x={float(detection.get('center_x', 0)):.2f} | "
                f"y={float(detection.get('center_y', 0)):.2f}"
            )

        print("=" * 60)
        print()

        # ====================================================
        # STEP 2
        # STAFF GROUPING
        # ====================================================

        print(
            "2. Building staff groups..."
        )

        group_result = (
            build_staff_groups(
                detection_result
            )
        )

        print(
            "   Retained staffs:",
            group_result[
                "retained_staff_count"
            ]
        )

        print(
            "   Assigned noteheads:",
            group_result[
                "assigned_notehead_count"
            ]
        )

        # ====================================================
        # TEMP DEBUG - STAFF 2 NOTEHEADS NEAR FIRST MINUET CHORD
        # ====================================================
        print()
        print("=" * 60)
        print(
            "DEBUG: STAFF 2 NOTEHEADS NEAR FIRST MINUET CHORD"
        )
        print("=" * 60)

        staff_2_noteheads = []

        for group in group_result.get(
            "groups",
            []
        ):
            if int(
                group.get(
                    "staff_number",
                    0
                )
            ) != 2:
                continue

            for notehead in group.get(
                "noteheads",
                []
            ):
                center_x = float(
                    notehead.get(
                        "center_x",
                        0
                    )
                )

                center_y = float(
                    notehead.get(
                        "center_y",
                        0
                    )
                )

                if (
                    140 <= center_x <= 172
                    and
                    220 <= center_y <= 270
                ):
                    staff_2_noteheads.append(
                        notehead
                    )

        staff_2_noteheads.sort(
            key=lambda item: float(
                item.get(
                    "center_y",
                    0
                )
            )
        )

        print(
            "Staff 2 noteheads in region:",
            len(
                staff_2_noteheads
            )
        )

        for index, notehead in enumerate(
            staff_2_noteheads,
            start=1
        ):
            print(
                f"   {index}. "
                f"{notehead.get('class_name')} | "
                f"conf={float(notehead.get('confidence', 0)):.3f} | "
                f"x={float(notehead.get('center_x', 0)):.2f} | "
                f"y={float(notehead.get('center_y', 0)):.2f}"
            )

        print("=" * 60)
        print()

        # ====================================================
        # STEP 3
        # PITCH RECOGNITION
        # ====================================================

        print(
            "3. Recognizing pitches..."
        )

        pitch_result = (
            recognize_pitches(
                group_result=
                    group_result,

                detection_result=
                    detection_result
            )
        )

        recognized_notes = (
            pitch_result[
                "notes"
            ]
        )

        print(
            "   Recognized notes:",
            len(
                recognized_notes
            )
        )

        # Drop rests/specks detected as notes and
        # same-pitch duplicate detections.
        recognized_notes, false_notes_removed = (
            remove_false_noteheads(
                recognized_notes,
                detection_result.get(
                    "detections",
                    []
                )
            )
        )

        pitch_result[
            "notes"
        ] = recognized_notes

        print(
            "   False/duplicate notes removed:",
            len(
                false_notes_removed
            )
        )

        for removed_note, reason in false_notes_removed:

            print(
                "      Staff",
                removed_note.get(
                    "staff_number"
                ),
                "|",
                removed_note.get(
                    "pitch"
                ),
                "| x=",
                round(
                    float(
                        removed_note.get(
                            "center_x",
                            0.0
                        )
                    ),
                    1
                ),
                "| y=",
                round(
                    float(
                        removed_note.get(
                            "center_y",
                            0.0
                        )
                    ),
                    1
                ),
                "|",
                reason
            )

        # ====================================================
        # PITCH-RECOGNITION CLEANUP DEBUG
        # ====================================================

        cleanup_info = pitch_result.get(
            "notehead_cleanup",
            {}
        )

        duplicate_removed = pitch_result.get(
            "duplicate_noteheads_removed",
            []
        )

        outlier_removed = pitch_result.get(
            "outlier_noteheads_removed",
            []
        )

        print(
            "   Raw noteheads entering pitch recognition:",
            cleanup_info.get(
                "raw_noteheads",
                0
            )
        )

        print(
            "   Duplicate noteheads removed:",
            cleanup_info.get(
                "duplicate_noteheads_removed",
                len(
                    duplicate_removed
                )
            )
        )

        print(
            "   Pitch outliers removed:",
            cleanup_info.get(
                "outlier_noteheads_removed",
                len(
                    outlier_removed
                )
            )
        )

        print(
            "   Final noteheads after pitch cleanup:",
            cleanup_info.get(
                "final_noteheads",
                len(
                    recognized_notes
                )
            )
        )

        if duplicate_removed:

            print()
            print(
                "   DUPLICATE NOTEHEADS REMOVED:"
            )

            for item in duplicate_removed:

                discarded = item.get(
                    "discarded",
                    {}
                )

                retained = item.get(
                    "retained",
                    {}
                )

                print(
                    "      Discarded:",
                    discarded.get(
                        "class_name"
                    ),
                    "| conf=",
                    round(
                        float(
                            discarded.get(
                                "confidence",
                                0.0
                            )
                        ),
                        3
                    ),
                    "| x=",
                    round(
                        float(
                            discarded.get(
                                "center_x",
                                0.0
                            )
                        ),
                        2
                    ),
                    "| y=",
                    round(
                        float(
                            discarded.get(
                                "center_y",
                                0.0
                            )
                        ),
                        2
                    ),
                    "| retained:",
                    retained.get(
                        "class_name"
                    ),
                    "| IoU=",
                    item.get(
                        "iou"
                    ),
                    "| containment=",
                    item.get(
                        "containment"
                    )
                )

        if outlier_removed:

            print()
            print(
                "   PITCH OUTLIERS REMOVED:"
            )

            for item in outlier_removed:

                print(
                    "      Staff",
                    item.get(
                        "staff_number"
                    ),
                    "|",
                    item.get(
                        "class_name"
                    ),
                    "| conf=",
                    round(
                        float(
                            item.get(
                                "confidence",
                                0.0
                            )
                        ),
                        3
                    ),
                    "| x=",
                    round(
                        float(
                            item.get(
                                "center_x",
                                0.0
                            )
                        ),
                        2
                    ),
                    "| y=",
                    round(
                        float(
                            item.get(
                                "center_y",
                                0.0
                            )
                        ),
                        2
                    ),
                    "| raw_position=",
                    item.get(
                        "raw_position"
                    ),
                    "| position_steps=",
                    item.get(
                        "position_steps"
                    ),
                    "|",
                    item.get(
                        "reason"
                    )
                )

        print()

        # ====================================================
        # STEP 4
        # KEY SIGNATURE
        # ====================================================

        print(
            "4. Applying key signatures..."
        )

        key_result = (
            apply_key_signatures(
                recognized_notes=
                    recognized_notes,

                group_result=
                    group_result,

                detection_result=
                    detection_result
            )
        )

        recognized_notes = (
            key_result[
                "notes"
            ]
        )

        majority_flat_count = (
            key_result[
                "majority_flat_count"
            ]
        )

        majority_sharp_count = (
            key_result[
                "majority_sharp_count"
            ]
        )

        print(
            "   Majority flats:",
            majority_flat_count
        )

        print(
            "   Majority sharps:",
            majority_sharp_count
        )

        if majority_flat_count > 0:

            key_signature_text = (
                f"{majority_flat_count} "
                f"flat(s)"
            )

        elif majority_sharp_count > 0:

            key_signature_text = (
                f"{majority_sharp_count} "
                f"sharp(s)"
            )

        else:

            key_signature_text = (
                "No sharps or flats"
            )

        # ====================================================
        # STEP 5
        # WRITTEN ACCIDENTALS
        # ====================================================

        print(
            "5. Applying written accidentals..."
        )

        accidental_result = (
            apply_written_accidentals(
                notes_with_keys=
                    recognized_notes,

                group_result=
                    group_result,

                detection_result=
                    detection_result
            )
        )

        recognized_notes = (
            accidental_result[
                "notes"
            ]
        )

        accidental_summary = (
            accidental_result[
                "summary"
            ]
        )

        print(
            "   Raw accidentals:",
            accidental_summary[
                "raw_detected"
            ]
        )

        print(
            "   Unique accidentals:",
            accidental_summary[
                "unique_detected"
            ]
        )

        print(
            "   Successfully applied:",
            accidental_summary[
                "successfully_applied"
            ]
        )

        print(
            "   Unmatched:",
            accidental_summary[
                "unmatched"
            ]
        )

        # ====================================================
        # STEP 6
        # AUTOMATIC LAYOUT
        # ====================================================

        print(
            "6. Analyzing sheet and "
            "creating automatic layout..."
        )

        annotation_result = (
            draw_pitch_annotations(
                image_path=
                    image_path,

                recognized_notes=
                    recognized_notes,

                source_type=
                    source_type
            )
        )

        annotated_filename = (
            annotation_result[
                "filename"
            ]
        )

        display_notes = (
            annotation_result[
                "notes"
            ]
        )

        sheet_profile = (
            annotation_result[
                "sheet_profile"
            ]
        )

        chords = (
            annotation_result.get(
                "chords",
                []
            )
        )

        # ====================================================
        # BUILD WEB NOTE DATA
        # ====================================================

        web_notes = []

        for note in display_notes:

            web_notes.append({

                "pitch":
                    note.get(
                        "final_pitch",
                        note.get(
                            "pitch",
                            "Unknown"
                        )
                    ),

                "base_pitch":
                    note.get(
                        "pitch",
                        "Unknown"
                    ),

                "accidental_source":
                    note.get(
                        "accidental_source",
                        "Natural"
                    ),

                "staff_number":
                    note.get(
                        "staff_number",
                        0
                    ),

                "clef":
                    note.get(
                        "clef_name",
                        "Unknown"
                    ),

                "confidence":
                    round(
                        float(
                            note.get(
                                "confidence",
                                0
                            )
                        )
                        * 100,
                        2
                    ),

                "bbox": [

                    note.get(
                        "x1",
                        0
                    ),

                    note.get(
                        "y1",
                        0
                    ),

                    note.get(
                        "x2",
                        0
                    ),

                    note.get(
                        "y2",
                        0
                    )
                ],

                "center_x":
                    note.get(
                        "center_x",
                        0
                    ),

                "center_y":
                    note.get(
                        "center_y",
                        0
                    ),

                "source_bbox": [

                    note.get(
                        "source_x1",
                        0
                    ),

                    note.get(
                        "source_y1",
                        0
                    ),

                    note.get(
                        "source_x2",
                        0
                    ),

                    note.get(
                        "source_y2",
                        0
                    )
                ],

                "source_center_x":
                    note.get(
                        "source_center_x",
                        0
                    ),

                "source_center_y":
                    note.get(
                        "source_center_y",
                        0
                    ),

                "is_chord_member":
                    bool(
                        note.get(
                            "_is_chord_member",
                            False
                        )
                    ),

                "chord_id":
                    note.get(
                        "_chord_id"
                    )
            })

        # ====================================================
        # STEP 7
        # SAVE JSON
        # ====================================================

        print(
            "7. Saving structured JSON..."
        )

        json_filename = (
            save_result_json(
                image_path=
                    image_path,

                web_notes=
                    web_notes,

                chords=
                    chords,

                detection_result=
                    detection_result,

                group_result=
                    group_result,

                key_signature_text=
                    key_signature_text,

                accidental_summary=
                    accidental_summary,

                sheet_profile=
                    sheet_profile
            )
        )

        # ====================================================
        # COMPLETE
        # ====================================================

        print()

        print(
            "✅ MusAid recognition "
            "completed."
        )

        print(
            "   Automatic layout:",
            sheet_profile
        )

        print(
            "=" * 60
        )

        print()

        return {

            "success":
                True,

            "detections":
                web_notes,

            "notes":
                web_notes,

            "total_detections":
                detection_result[
                    "detection_count"
                ],

            "recognized_notes":
                len(
                    recognized_notes
                ),

            "staff_count":
                group_result[
                    "retained_staff_count"
                ],

            "key_signature":
                key_signature_text,

            "written_accidentals":
                accidental_summary[
                    "unique_detected"
                ],

            "accidentals_applied":
                accidental_summary[
                    "successfully_applied"
                ],

            "unmatched_accidentals":
                accidental_summary[
                    "unmatched"
                ],

            "duplicate_accidentals_removed":
                accidental_summary.get(
                    "duplicates_removed",
                    0
                ),

            "annotated_image":
                annotated_filename,

            "json_file":
                json_filename,

            "layout_profile":
                sheet_profile,

            "source_type":
                source_type,

            "chord_count":
                len(
                    chords
                ),

            "model_used":
                f"YOLOv8 + MusAid OMR "
                f"({MODEL_CHOICES[model_key]['label']} model)"
        }

    except Exception as error:

        print(
            "❌ Recognition error:",
            error
        )

        traceback.print_exc()

        return {

            "success":
                False,

            "error":
                str(
                    error
                ),

            "detections":
                [],

            "notes":
                [],

            "total_detections":
                0,

            "recognized_notes":
                0
        }


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print(
        "🚀 Starting MusAid "
        "Flask server..."
    )

    print(
        "📊 Default model:",
        (
            f"✅ {default_model_key()}"
            if default_model_key() in loaded_models
            else "❌ Not loaded"
        )
    )

    print(
        "📊 Models available:",
        ", ".join(available_model_keys()) or "none"
    )

    print(
        f"📁 Upload folder: "
        f"{UPLOAD_FOLDER}"
    )

    print(
        f"📁 Output folder: "
        f"{OUTPUT_FOLDER}"
    )

    print(
        "🌐 Server running at:"
    )

    print(
        "http://127.0.0.1:8000"
    )

    app.run(
    debug=True,
    host="0.0.0.0",
    port=8000,
    ssl_context="adhoc"
)
