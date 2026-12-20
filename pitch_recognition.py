# pitch_recognition.py
# MusAid Pitch Recognition Functions

from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


NOTE_SEQUENCE = [
    "C", "D", "E", "F", "G", "A", "B"
]


# Permits a wide ledger-line range while removing extreme
# false detections such as F12 and A11.
MAXIMUM_ABSOLUTE_POSITION_STEPS = 24


def move_diatonic(
    start_note,
    start_octave,
    steps
):
    """
    Moves through musical letter names by diatonic staff steps.
    """

    start_index = NOTE_SEQUENCE.index(
        start_note
    )

    absolute_index = (
        start_octave * 7
        + start_index
        + int(steps)
    )

    octave, note_index = divmod(
        absolute_index,
        7
    )

    return (
        f"{NOTE_SEQUENCE[note_index]}"
        f"{octave}"
    )


def nearest_value_with_parity(
    value,
    required_parity
):
    """
    Forces the calculated staff position to agree with whether
    the detected notehead is on a line or in a space.

    Even position:
        staff line

    Odd position:
        staff space
    """

    rounded = round(value)

    if rounded % 2 == required_parity:
        return rounded

    lower = rounded - 1
    upper = rounded + 1

    if (
        abs(value - lower)
        <= abs(value - upper)
    ):
        return lower

    return upper


def cluster_rows(rows):
    """
    Combines adjacent image rows into one line center.
    """

    if len(rows) == 0:
        return []

    groups = [[int(rows[0])]]

    for row in rows[1:]:
        row = int(row)

        if (
            row
            <= groups[-1][-1] + 1
        ):
            groups[-1].append(row)

        else:
            groups.append([row])

    return [
        float(np.mean(group))
        for group in groups
    ]


def choose_best_five_lines(
    candidate_rows,
    expected_center,
    expected_spacing
):
    """
    Selects the five most evenly spaced horizontal lines.
    """

    if len(candidate_rows) < 5:
        return None

    candidate_rows = sorted(
        candidate_rows
    )

    best_lines = None
    best_score = float("inf")

    for selected in combinations(
        candidate_rows,
        5
    ):
        selected = np.array(
            selected,
            dtype=float
        )

        spacings = np.diff(
            selected
        )

        if np.any(spacings <= 0):
            continue

        median_spacing = float(
            np.median(spacings)
        )

        if (
            median_spacing
            < expected_spacing * 0.55
        ):
            continue

        if (
            median_spacing
            > expected_spacing * 1.65
        ):
            continue

        spacing_error = float(
            np.mean(
                np.abs(
                    spacings
                    - median_spacing
                )
            )
        )

        center_error = abs(
            float(np.mean(selected))
            - expected_center
        )

        expected_spacing_error = abs(
            median_spacing
            - expected_spacing
        )

        score = (
            spacing_error * 4.0
            + center_error * 0.35
            + expected_spacing_error
        )

        if score < best_score:
            best_score = score
            best_lines = (
                selected.tolist()
            )

    return best_lines


def detect_five_staff_lines(
    grayscale_image,
    staff_detection,
    spacing_hint=None
):
    """
    Detects the five actual staff lines inside and around one
    YOLO staff bounding box.

    spacing_hint: line spacing measured on the other staves of
    the page. Used when the YOLO box covers only part of the
    staff, so the spacing guessed from the box is too small.

    Falls back to the YOLO staff box if detection fails.
    """

    image_height, image_width = (
        grayscale_image.shape[:2]
    )

    staff_x1 = int(
        max(
            0,
            round(
                staff_detection["x1"]
            )
        )
    )

    staff_x2 = int(
        min(
            image_width,
            round(
                staff_detection["x2"]
            )
        )
    )

    staff_y1 = float(
        staff_detection["y1"]
    )

    staff_y2 = float(
        staff_detection["y2"]
    )

    expected_center = (
        staff_y1 + staff_y2
    ) / 2.0

    if spacing_hint:

        # Search an area as tall as a full staff with the
        # page's real spacing, around the partial box.
        staff_height = max(
            staff_y2 - staff_y1,
            float(spacing_hint) * 4.0
        )

        staff_y1 = min(
            staff_y1,
            expected_center - staff_height / 2.0
        )

        staff_y2 = max(
            staff_y2,
            expected_center + staff_height / 2.0
        )

        staff_height = staff_y2 - staff_y1

        expected_spacing = float(
            spacing_hint
        )

    else:

        staff_height = max(
            staff_y2 - staff_y1,
            4.0
        )

        expected_spacing = (
            staff_height / 4.0
        )

    margin_y = int(
        round(
            staff_height * 0.75
        )
    )

    crop_y1 = max(
        0,
        int(round(staff_y1))
        - margin_y
    )

    crop_y2 = min(
        image_height,
        int(round(staff_y2))
        + margin_y
    )

    staff_width = max(
        staff_x2 - staff_x1,
        1
    )

    crop_x1 = min(
        staff_x2 - 1,
        staff_x1
        + int(staff_width * 0.14)
    )

    crop_x2 = staff_x2

    crop = grayscale_image[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]

    if crop.size == 0:
        fallback = [
            staff_y1
            + expected_spacing * index
            for index in range(5)
        ]

        return {
            "lines": fallback,
            "spacing":
                expected_spacing,
            "source":
                "YOLO Box Fallback"
        }

    binary = cv2.adaptiveThreshold(
        crop,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12
    )

    horizontal_kernel_width = max(
        15,
        int(crop.shape[1] * 0.12)
    )

    horizontal_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                horizontal_kernel_width,
                1
            )
        )
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    projection = np.sum(
        horizontal > 0,
        axis=1
    ).astype(float)

    if (
        projection.size == 0
        or projection.max() <= 0
    ):
        fallback = [
            staff_y1
            + expected_spacing * index
            for index in range(5)
        ]

        return {
            "lines": fallback,
            "spacing":
                expected_spacing,
            "source":
                "YOLO Box Fallback"
        }

    projection = np.convolve(
        projection,
        np.ones(3) / 3.0,
        mode="same"
    )

    threshold = max(
        projection.max() * 0.30,
        crop.shape[1] * 0.08
    )

    strong_rows = np.where(
        projection >= threshold
    )[0]

    local_candidates = cluster_rows(
        strong_rows
    )

    global_candidates = [
        row + crop_y1
        for row in local_candidates
    ]

    allowed_distance = (
        staff_height * 1.25
    )

    global_candidates = [
        row
        for row in global_candidates
        if abs(
            row - expected_center
        ) <= allowed_distance
    ]

    detected_lines = (
        choose_best_five_lines(
            candidate_rows=
                global_candidates,
            expected_center=
                expected_center,
            expected_spacing=
                expected_spacing
        )
    )

    if detected_lines is None:
        detected_lines = [
            staff_y1
            + expected_spacing * index
            for index in range(5)
        ]

        source = (
            "YOLO Box Fallback"
        )

    else:
        source = (
            "Detected Staff Lines"
        )

    detected_lines = sorted(
        float(line)
        for line in detected_lines
    )

    detected_spacing = float(
        np.median(
            np.diff(detected_lines)
        )
    )

    return {
        "lines": detected_lines,
        "spacing":
            detected_spacing,
        "source": source
    }


# ============================================================
# NOTEHEAD CLEANUP FUNCTIONS
# ============================================================

def notehead_box_area(notehead):
    """
    Returns the bounding-box area of one notehead.
    """

    width = max(
        0.0,
        float(notehead["x2"])
        - float(notehead["x1"])
    )

    height = max(
        0.0,
        float(notehead["y2"])
        - float(notehead["y1"])
    )

    return width * height


def calculate_notehead_overlap(
    first,
    second
):
    """
    Calculates IoU and containment between two notehead boxes.
    """

    intersection_x1 = max(
        float(first["x1"]),
        float(second["x1"])
    )

    intersection_y1 = max(
        float(first["y1"]),
        float(second["y1"])
    )

    intersection_x2 = min(
        float(first["x2"]),
        float(second["x2"])
    )

    intersection_y2 = min(
        float(first["y2"]),
        float(second["y2"])
    )

    intersection_width = max(
        0.0,
        intersection_x2
        - intersection_x1
    )

    intersection_height = max(
        0.0,
        intersection_y2
        - intersection_y1
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    first_area = notehead_box_area(
        first
    )

    second_area = notehead_box_area(
        second
    )

    union_area = (
        first_area
        + second_area
        - intersection_area
    )

    iou = (
        intersection_area / union_area
        if union_area > 0
        else 0.0
    )

    smaller_area = min(
        first_area,
        second_area
    )

    containment = (
        intersection_area / smaller_area
        if smaller_area > 0
        else 0.0
    )

    return {
        "iou": iou,
        "containment":
            containment
    }


def notehead_center_distance(
    first,
    second
):
    """
    Returns the distance between two notehead centers.
    """

    horizontal_difference = (
        float(first["center_x"])
        - float(second["center_x"])
    )

    vertical_difference = (
        float(first["center_y"])
        - float(second["center_y"])
    )

    return (
        horizontal_difference ** 2
        + vertical_difference ** 2
    ) ** 0.5


def notehead_average_height(
    first,
    second
):
    """
    Returns the average bounding-box height.
    """

    first_height = max(
        float(first["y2"])
        - float(first["y1"]),
        1.0
    )

    second_height = max(
        float(second["y2"])
        - float(second["y1"]),
        1.0
    )

    return (
        first_height
        + second_height
    ) / 2.0


def noteheads_are_duplicates(
    first,
    second,
    minimum_iou=0.65,
    minimum_containment=0.85,
    same_position_iou=0.40,
    same_position_center_factor=0.70
):
    """
    Determines whether two detections represent the same
    printed notehead.

    Standard rule:
        Very strong box overlap is required.

    Relaxed rule:
        When both detections belong to the same calculated staff
        position, a lower IoU threshold is allowed. This removes
        cases where one printed notehead is classified as both a
        half note and a black note.

    Notes on different staff positions are preserved, even when
    they are very close together.
    """

    overlap = calculate_notehead_overlap(
        first,
        second
    )

    first_position = first.get(
        "calculated_position_steps"
    )

    second_position = second.get(
        "calculated_position_steps"
    )

    same_position = (
        first_position is not None
        and second_position is not None
        and first_position
        == second_position
    )

    center_distance = (
        notehead_center_distance(
            first,
            second
        )
    )

    average_height = (
        notehead_average_height(
            first,
            second
        )
    )

    strong_overlap = (
        overlap["iou"]
        >= minimum_iou
        or overlap["containment"]
        >= minimum_containment
    )

    same_position_overlap = (
        same_position
        and overlap["iou"]
        >= same_position_iou
        and center_distance
        <= average_height
        * same_position_center_factor
    )

    return (
        strong_overlap
        or same_position_overlap
    )


def remove_duplicate_noteheads(
    noteheads
):
    """
    Removes duplicate notehead detections.

    The highest-confidence detection is retained.
    """

    sorted_noteheads = sorted(
        noteheads,
        key=lambda item:
            float(
                item.get(
                    "confidence",
                    0.0
                )
            ),
        reverse=True
    )

    retained = []
    duplicates_removed = []

    for candidate in sorted_noteheads:
        duplicate_of = None
        duplicate_overlap = None

        for existing in retained:
            if noteheads_are_duplicates(
                candidate,
                existing
            ):
                duplicate_of = existing

                duplicate_overlap = (
                    calculate_notehead_overlap(
                        candidate,
                        existing
                    )
                )

                break

        if duplicate_of is None:
            retained.append(
                candidate
            )

        else:
            duplicates_removed.append({
                "discarded":
                    candidate.copy(),
                "retained":
                    duplicate_of.copy(),
                "iou":
                    round(
                        duplicate_overlap[
                            "iou"
                        ],
                        4
                    ),
                "containment":
                    round(
                        duplicate_overlap[
                            "containment"
                        ],
                        4
                    ),
                "reason":
                    (
                        "Strongly overlapping or "
                        "same-position notehead detections"
                    )
            })

    retained.sort(
        key=lambda item: (
            float(item["center_x"]),
            float(item["center_y"])
        )
    )

    return (
        retained,
        duplicates_removed
    )


def calculate_position_steps(
    note,
    bottom_line_y,
    half_spacing
):
    """
    Calculates a note's staff position.
    """

    raw_steps = (
        bottom_line_y
        - float(note["center_y"])
    ) / half_spacing

    class_name = note["class_name"]

    if "OnLine" in class_name:
        position_steps = (
            nearest_value_with_parity(
                raw_steps,
                required_parity=0
            )
        )

    elif "InSpace" in class_name:
        position_steps = (
            nearest_value_with_parity(
                raw_steps,
                required_parity=1
            )
        )

    else:
        position_steps = round(
            raw_steps
        )

    return (
        raw_steps,
        position_steps
    )


def recognize_pitches(
    group_result,
    detection_result
):
    """
    Determines pitches from the actual five staff lines.

    Improvements:
        - calculates notehead staff positions before duplicate
          filtering;
        - removes strongly overlapping detections;
        - removes lower-overlap duplicates when both detections
          occupy the same staff position;
        - rejects extreme pitch outliers;
        - preserves close notes on different staff positions.
    """

    image_path = Path(
        detection_result["image_path"]
    )

    grayscale_image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if grayscale_image is None:
        raise FileNotFoundError(
            f"Could not read image: "
            f"{image_path}"
        )

    recognized_notes = []
    staff_line_results = {}

    duplicate_noteheads_removed = []
    outlier_noteheads_removed = []

    raw_notehead_count = 0
    cleaned_notehead_count = 0

    # First find the staff lines of every staff. If some staves
    # fail (their YOLO box covers only part of the staff), retry
    # them using the line spacing measured on the others.
    line_info_by_staff = {}

    for group in group_result["groups"]:

        if group["clef"] is None:
            continue

        line_info_by_staff[
            group["staff_number"]
        ] = detect_five_staff_lines(
            grayscale_image=
                grayscale_image,
            staff_detection=
                group["staff"]
        )

    measured_spacings = [
        float(info["spacing"])
        for info in line_info_by_staff.values()
        if info["source"] == "Detected Staff Lines"
    ]

    if measured_spacings:

        page_spacing = float(
            np.median(measured_spacings)
        )

        for group in group_result["groups"]:

            info = line_info_by_staff.get(
                group["staff_number"]
            )

            if (
                info is None
                or info["source"] == "Detected Staff Lines"
            ):
                continue

            retry = detect_five_staff_lines(
                grayscale_image=
                    grayscale_image,
                staff_detection=
                    group["staff"],
                spacing_hint=
                    page_spacing
            )

            if retry["source"] == "Detected Staff Lines":

                retry["source"] = (
                    "Detected Staff Lines (page spacing)"
                )

                line_info_by_staff[
                    group["staff_number"]
                ] = retry

    for group in group_result["groups"]:
        staff_number = (
            group["staff_number"]
        )

        staff = group["staff"]
        clef = group["clef"]

        if clef is None:
            continue

        staff_line_info = (
            line_info_by_staff[
                staff_number
            ]
        )

        staff_lines = (
            staff_line_info["lines"]
        )

        line_spacing = float(
            staff_line_info["spacing"]
        )

        staff_line_results[
            staff_number
        ] = staff_line_info

        if line_spacing <= 0:
            continue

        bottom_line_y = (
            staff_lines[-1]
        )

        half_spacing = (
            line_spacing / 2.0
        )

        clef_name = clef[
            "class_name"
        ]

        # Make copies so diagnostic metadata does not alter the
        # original group-result detections.
        raw_noteheads = [
            notehead.copy()
            for notehead in group[
                "noteheads"
            ]
        ]

        raw_notehead_count += len(
            raw_noteheads
        )

        # Calculate each detection's staff position before
        # duplicate filtering.
        for notehead in raw_noteheads:
            (
                preliminary_raw_steps,
                preliminary_position
            ) = calculate_position_steps(
                note=notehead,
                bottom_line_y=
                    bottom_line_y,
                half_spacing=
                    half_spacing
            )

            notehead[
                "calculated_raw_steps"
            ] = preliminary_raw_steps

            notehead[
                "calculated_position_steps"
            ] = preliminary_position

        (
            cleaned_noteheads,
            staff_duplicates
        ) = remove_duplicate_noteheads(
            raw_noteheads
        )

        for duplicate in staff_duplicates:
            duplicate[
                "staff_number"
            ] = staff_number

            duplicate_noteheads_removed.append(
                duplicate
            )

        valid_noteheads = []

        for note in cleaned_noteheads:
            raw_steps = float(
                note.get(
                    "calculated_raw_steps",
                    0.0
                )
            )

            position_steps = int(
                note.get(
                    "calculated_position_steps",
                    round(raw_steps)
                )
            )

            if (
                abs(position_steps)
                > MAXIMUM_ABSOLUTE_POSITION_STEPS
            ):
                outlier_noteheads_removed.append({
                    "staff_number":
                        staff_number,
                    "class_name":
                        note["class_name"],
                    "confidence":
                        float(
                            note.get(
                                "confidence",
                                0.0
                            )
                        ),
                    "center_x":
                        float(
                            note["center_x"]
                        ),
                    "center_y":
                        float(
                            note["center_y"]
                        ),
                    "raw_position":
                        round(
                            raw_steps,
                            4
                        ),
                    "position_steps":
                        position_steps,
                    "reason":
                        (
                            "Extreme distance from "
                            "assigned staff"
                        )
                })

                continue

            valid_noteheads.append({
                "note": note,
                "raw_steps":
                    raw_steps,
                "position_steps":
                    position_steps
            })

        cleaned_notehead_count += len(
            valid_noteheads
        )

        for valid_item in valid_noteheads:
            note = valid_item["note"]

            raw_steps = valid_item[
                "raw_steps"
            ]

            position_steps = valid_item[
                "position_steps"
            ]

            class_name = note[
                "class_name"
            ]

            if clef_name == "clefG":
                pitch = move_diatonic(
                    "E",
                    4,
                    position_steps
                )

                readable_clef = (
                    "Treble Clef"
                )

            elif clef_name == "clefF":
                pitch = move_diatonic(
                    "G",
                    2,
                    position_steps
                )

                readable_clef = (
                    "Bass Clef"
                )

            else:
                pitch = "Unknown"
                readable_clef = (
                    clef_name
                )

            recognized_notes.append({
                "staff_number":
                    staff_number,
                "clef":
                    clef_name,
                "clef_name":
                    readable_clef,
                "pitch":
                    pitch,
                "final_pitch":
                    pitch,
                "symbol":
                    class_name,
                "confidence":
                    note["confidence"],
                "x1":
                    note["x1"],
                "y1":
                    note["y1"],
                "x2":
                    note["x2"],
                "y2":
                    note["y2"],
                "center_x":
                    note["center_x"],
                "center_y":
                    note["center_y"],
                "position_steps":
                    position_steps,
                "raw_position":
                    round(
                        raw_steps,
                        4
                    ),
                "line_spacing":
                    round(
                        line_spacing,
                        4
                    ),
                "staff_lines": [
                    round(line, 3)
                    for line in staff_lines
                ],
                "staff_line_source":
                    staff_line_info[
                        "source"
                    ]
            })

    recognized_notes.sort(
        key=lambda note: (
            note["staff_number"],
            note["center_x"],
            note["center_y"]
        )
    )

    return {
        "notes":
            recognized_notes,

        "staff_lines":
            staff_line_results,

        "notehead_cleanup": {
            "raw_noteheads":
                raw_notehead_count,
            "duplicate_noteheads_removed":
                len(
                    duplicate_noteheads_removed
                ),
            "outlier_noteheads_removed":
                len(
                    outlier_noteheads_removed
                ),
            "final_noteheads":
                cleaned_notehead_count
        },

        "duplicate_noteheads_removed":
            duplicate_noteheads_removed,

        "outlier_noteheads_removed":
            outlier_noteheads_removed
    }


# ============================================================
# END OF FILE - NO EXECUTION CODE
# ============================================================