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
# LOAD YOLO MODEL
# ============================================================

model = None

MODEL_PATH = os.path.join(
    MODEL_FOLDER,
    "best.pt"
)


def load_model():

    global model

    try:

        if not os.path.exists(
            MODEL_PATH
        ):

            print(
                f"❌ Model not found: "
                f"{MODEL_PATH}"
            )

            model = None
            return False

        print(
            f"🔄 Loading model from: "
            f"{MODEL_PATH}"
        )

        model = YOLO(
            MODEL_PATH
        )

        print(
            "✅ MusAid YOLO model loaded."
        )

        return True

    except Exception as error:

        print(
            f"❌ Model loading error: "
            f"{error}"
        )

        model = None
        return False


load_model()


# ============================================================
# MAIN ROUTES
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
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
        image_path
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

    return (
        f"Model loaded: "
        f"{model is not None}"
    )


# ============================================================
# BASIC HELPERS
# ============================================================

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

        global_width_scale = (
            1.30
        )

    # Allow dense passages to use the full
    # horizontal expansion needed to preserve
    # Canon-sized labels.
    global_width_scale = min(
        global_width_scale,
        1.62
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

def place_staff_labels(
    annotated,
    staff_notes,
    label_area,
    settings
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

    horizontal_gap = 5

    label_metrics = []

    for note in sorted_notes:

        label = str(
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

    # Clamp to readable bounds.
    font_scale = float(
        clamp(
            allowed_scale,
            minimum_font_scale,
            base_font_scale
        )
    )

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

        # White outline makes labels readable over notation.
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
        "fallback": fallback_count,
        "used_font_scale": round(
            font_scale,
            3
        )
    }


# ============================================================
# DRAW SELF-ADJUSTING ANNOTATIONS
# ============================================================

def draw_pitch_annotations(
    image_path,
    recognized_notes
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
    # DENSE-SHEET CORRECTION ONLY
    # ========================================================
    #
    # Canon/simple and normal sheets keep the original recognized
    # notes exactly as they are.
    #
    # Dense sheets such as Vivaldi get a layout-only visual-staff
    # correction so first-line labels cannot fall into Staff 2.
    # ========================================================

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
                    settings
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
    image_path
):

    global model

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
                    recognized_notes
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

            "chord_count":
                len(
                    chords
                ),

            "model_used":
                "YOLOv8 + MusAid OMR"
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
        "📊 Model status:",
        (
            "✅ Loaded"
            if model is not None
            else "❌ Not loaded"
        )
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
        host="127.0.0.1",
        port=8000
    )