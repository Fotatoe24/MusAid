# ============================================================
# MUSAID RECOGNITION ENGINE v1
# CELL 11 - APPLY WRITTEN ACCIDENTALS
# UPDATED: STRICT DUPLICATE FILTER + ONE-TO-ONE MATCHING
# ============================================================

from collections import defaultdict
import copy


ACCIDENTAL_SYMBOLS = {
    "accidentalSharp": "♯",
    "accidentalFlat": "♭",
    "accidentalNatural": "♮",
    "accidentalDoubleSharp": "𝄪",
    "accidentalDoubleFlat": "𝄫",
}


def detection_center_x(detection):
    """
    Returns the horizontal center of a detection.
    """

    if "center_x" in detection:
        return float(detection["center_x"])

    return (
        float(detection["x1"])
        + float(detection["x2"])
    ) / 2.0


def detection_center_y(detection):
    """
    Returns the vertical center of a detection.
    """

    if "center_y" in detection:
        return float(detection["center_y"])

    return (
        float(detection["y1"])
        + float(detection["y2"])
    ) / 2.0


def detection_confidence(detection):
    """
    Safely returns the confidence of a detection.
    """

    return float(
        detection.get(
            "confidence",
            detection.get("conf", 0.0)
        )
    )


def calculate_box_overlap(first, second):
    """
    Calculates intersection-over-union and containment
    between two bounding boxes.
    """

    first_x1 = float(first["x1"])
    first_y1 = float(first["y1"])
    first_x2 = float(first["x2"])
    first_y2 = float(first["y2"])

    second_x1 = float(second["x1"])
    second_y1 = float(second["y1"])
    second_x2 = float(second["x2"])
    second_y2 = float(second["y2"])

    intersection_x1 = max(
        first_x1,
        second_x1
    )

    intersection_y1 = max(
        first_y1,
        second_y1
    )

    intersection_x2 = min(
        first_x2,
        second_x2
    )

    intersection_y2 = min(
        first_y2,
        second_y2
    )

    intersection_width = max(
        0.0,
        intersection_x2 - intersection_x1
    )

    intersection_height = max(
        0.0,
        intersection_y2 - intersection_y1
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    first_area = max(
        0.0,
        first_x2 - first_x1
    ) * max(
        0.0,
        first_y2 - first_y1
    )

    second_area = max(
        0.0,
        second_x2 - second_x1
    ) * max(
        0.0,
        second_y2 - second_y1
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
        "intersection_area":
            intersection_area,
        "iou":
            iou,
        "containment":
            containment
    }


def boxes_are_duplicate(
    first,
    second,
    minimum_iou=0.45,
    minimum_containment=0.75
):
    """
    Treats two accidental detections as duplicates only when
    their bounding boxes strongly overlap.

    Nearby center positions alone are no longer enough.
    This prevents two real accidentals in a dense chord from
    being merged incorrectly.
    """

    overlap = calculate_box_overlap(
        first,
        second
    )

    return (
        overlap["iou"] >= minimum_iou
        or overlap["containment"]
        >= minimum_containment
    )


def remove_duplicate_accidentals(
    accidentals
):
    """
    Removes only strongly overlapping accidental detections.

    When two boxes are considered duplicates, the
    higher-confidence detection is retained.
    """

    sorted_accidentals = sorted(
        accidentals,
        key=detection_confidence,
        reverse=True
    )

    retained = []
    duplicates_removed = []

    for accidental in sorted_accidentals:
        matching_retained = None
        matching_overlap = None

        for retained_accidental in retained:
            if boxes_are_duplicate(
                accidental,
                retained_accidental
            ):
                matching_retained = (
                    retained_accidental
                )

                matching_overlap = (
                    calculate_box_overlap(
                        accidental,
                        retained_accidental
                    )
                )

                break

        if matching_retained is None:
            retained.append(
                accidental
            )

        else:
            duplicates_removed.append({
                "discarded":
                    accidental,
                "retained":
                    matching_retained,
                "iou":
                    round(
                        matching_overlap["iou"],
                        4
                    ),
                "containment":
                    round(
                        matching_overlap[
                            "containment"
                        ],
                        4
                    ),
                "reason":
                    "Strong bounding-box overlap"
            })

    retained.sort(
        key=lambda accidental: (
            detection_center_y(
                accidental
            ),
            detection_center_x(
                accidental
            )
        )
    )

    return (
        retained,
        duplicates_removed
    )


def assign_accidentals_to_staffs(
    accidentals,
    staff_groups
):
    """
    Assigns every accidental to its nearest staff.
    """

    accidentals_by_staff = defaultdict(
        list
    )

    for accidental in accidentals:
        accidental_y = detection_center_y(
            accidental
        )

        nearest_group = min(
            staff_groups,
            key=lambda group: abs(
                accidental_y
                - float(
                    group["staff"][
                        "center_y"
                    ]
                )
            )
        )

        staff_number = nearest_group[
            "staff_number"
        ]

        accidental_copy = (
            accidental.copy()
        )

        accidental_copy[
            "assigned_staff_number"
        ] = staff_number

        accidentals_by_staff[
            staff_number
        ].append(
            accidental_copy
        )

    return accidentals_by_staff


def get_note_natural_pitch(note):
    """
    Returns the note's natural pitch without any accidental.

    Examples:
        F♯4 -> F4
        E♭3 -> E3
        C♮5 -> C5
    """

    pitch = str(
        note.get(
            "natural_pitch",
            note.get(
                "pitch",
                "Unknown"
            )
        )
    )

    if (
        not pitch
        or pitch == "Unknown"
    ):
        return "Unknown"

    pitch = (
        pitch
        .replace("𝄪", "")
        .replace("𝄫", "")
        .replace("♯", "")
        .replace("♭", "")
        .replace("♮", "")
        .replace("#", "")
        .replace("b", "")
    )

    return pitch


def apply_accidental_to_pitch(
    natural_pitch,
    accidental_class
):
    """
    Applies one written accidental to a natural pitch.
    """

    if (
        not natural_pitch
        or natural_pitch == "Unknown"
    ):
        return "Unknown"

    letter = natural_pitch[0]
    octave = natural_pitch[1:]

    if (
        accidental_class
        == "accidentalSharp"
    ):
        return f"{letter}♯{octave}"

    if (
        accidental_class
        == "accidentalFlat"
    ):
        return f"{letter}♭{octave}"

    if (
        accidental_class
        == "accidentalNatural"
    ):
        return f"{letter}{octave}"

    if (
        accidental_class
        == "accidentalDoubleSharp"
    ):
        return f"{letter}𝄪{octave}"

    if (
        accidental_class
        == "accidentalDoubleFlat"
    ):
        return f"{letter}𝄫{octave}"

    return natural_pitch


def build_accidental_note_candidates(
    accidentals_by_staff,
    notes_by_staff
):
    """
    Creates valid accidental-to-note candidate pairs.

    Rules:
        - Same staff only
        - Accidental must appear left of the note
        - Accidental must be close horizontally
        - Accidental must align vertically
    """

    candidates = []

    for (
        staff_number,
        accidentals
    ) in accidentals_by_staff.items():

        staff_notes = notes_by_staff.get(
            staff_number,
            []
        )

        for (
            accidental_index,
            accidental
        ) in enumerate(accidentals):

            accidental_x = (
                detection_center_x(
                    accidental
                )
            )

            accidental_y = (
                detection_center_y(
                    accidental
                )
            )

            for (
                note_index,
                note
            ) in enumerate(staff_notes):

                note_x = float(
                    note["center_x"]
                )

                note_y = float(
                    note["center_y"]
                )

                horizontal_distance = (
                    note_x
                    - accidental_x
                )

                vertical_distance = abs(
                    note_y
                    - accidental_y
                )

                line_spacing = max(
                    float(
                        note.get(
                            "line_spacing",
                            8.0
                        )
                    ),
                    1.0
                )

                # Written accidental must be
                # located before the note.
                if horizontal_distance <= 0:
                    continue

                maximum_horizontal_distance = max(
                    line_spacing * 5.5,
                    20.0
                )

                if (
                    horizontal_distance
                    > maximum_horizontal_distance
                ):
                    continue

                maximum_vertical_distance = max(
                    line_spacing * 1.15,
                    5.0
                )

                if (
                    vertical_distance
                    > maximum_vertical_distance
                ):
                    continue

                normalized_horizontal = (
                    horizontal_distance
                    / line_spacing
                )

                normalized_vertical = (
                    vertical_distance
                    / line_spacing
                )

                distance_score = (
                    normalized_horizontal
                    + normalized_vertical
                    * 2.0
                )

                confidence_bonus = (
                    detection_confidence(
                        accidental
                    )
                    * 0.20
                )

                final_score = (
                    distance_score
                    - confidence_bonus
                )

                candidates.append({
                    "staff_number":
                        staff_number,
                    "accidental_index":
                        accidental_index,
                    "note_index":
                        note_index,
                    "accidental":
                        accidental,
                    "horizontal_distance":
                        horizontal_distance,
                    "vertical_distance":
                        vertical_distance,
                    "score":
                        final_score
                })

    candidates.sort(
        key=lambda candidate:
            candidate["score"]
    )

    return candidates


def apply_written_accidentals(
    notes_with_keys,
    group_result,
    detection_result
):
    """
    Applies written accidentals using strict duplicate removal
    and one-to-one accidental-note matching.

    Improvements:
        - nearby real accidentals are preserved;
        - only strongly overlapping detections are removed;
        - one accidental modifies one note only;
        - one note receives one written accidental only;
        - key-signature pitch remains when no written
          accidental is attached.
    """

    staff_groups = group_result["groups"]

    detections = detection_result[
        "detections"
    ]

    # --------------------------------------------------------
    # 1. Collect written accidentals
    # --------------------------------------------------------

    raw_written_accidentals = [
        detection.copy()
        for detection in detections
        if detection.get(
            "class_name"
        ) in ACCIDENTAL_SYMBOLS
    ]

    # --------------------------------------------------------
    # 2. Remove strongly overlapping duplicates
    # --------------------------------------------------------

    (
        written_accidentals,
        duplicates_removed
    ) = remove_duplicate_accidentals(
        raw_written_accidentals
    )

    # --------------------------------------------------------
    # 3. Assign accidentals to staffs
    # --------------------------------------------------------

    accidentals_by_staff = (
        assign_accidentals_to_staffs(
            accidentals=
                written_accidentals,
            staff_groups=
                staff_groups
        )
    )

    # --------------------------------------------------------
    # 4. Prepare notes
    # --------------------------------------------------------

    updated_notes = [
        copy.deepcopy(note)
        for note in notes_with_keys
    ]

    updated_notes.sort(
        key=lambda note: (
            note["staff_number"],
            note["center_x"],
            note["center_y"]
        )
    )

    notes_by_staff = defaultdict(
        list
    )

    for note in updated_notes:
        notes_by_staff[
            note["staff_number"]
        ].append(note)

    # --------------------------------------------------------
    # 5. Create candidate matches
    # --------------------------------------------------------

    candidates = (
        build_accidental_note_candidates(
            accidentals_by_staff=
                accidentals_by_staff,
            notes_by_staff=
                notes_by_staff
        )
    )

    # --------------------------------------------------------
    # 6. Apply one-to-one matching
    # --------------------------------------------------------

    used_accidentals = set()
    used_notes = set()

    applied_accidentals = []

    for candidate in candidates:
        staff_number = candidate[
            "staff_number"
        ]

        accidental_index = candidate[
            "accidental_index"
        ]

        note_index = candidate[
            "note_index"
        ]

        accidental_key = (
            staff_number,
            accidental_index
        )

        note_key = (
            staff_number,
            note_index
        )

        if (
            accidental_key
            in used_accidentals
        ):
            continue

        if note_key in used_notes:
            continue

        accidental = (
            accidentals_by_staff[
                staff_number
            ][accidental_index]
        )

        note = notes_by_staff[
            staff_number
        ][note_index]

        accidental_class = (
            accidental["class_name"]
        )

        previous_pitch = note.get(
            "final_pitch",
            note.get(
                "pitch",
                "Unknown"
            )
        )

        natural_pitch = (
            get_note_natural_pitch(
                note
            )
        )

        new_pitch = (
            apply_accidental_to_pitch(
                natural_pitch=
                    natural_pitch,
                accidental_class=
                    accidental_class
            )
        )

        note["final_pitch"] = (
            new_pitch
        )

        note["accidental_source"] = (
            "Written Accidental"
        )

        note["written_accidental"] = (
            accidental_class
        )

        note[
            "written_accidental_confidence"
        ] = round(
            detection_confidence(
                accidental
            ),
            6
        )

        used_accidentals.add(
            accidental_key
        )

        used_notes.add(
            note_key
        )

        applied_accidentals.append({
            "staff_number":
                staff_number,
            "accidental_class":
                accidental_class,
            "accidental_symbol":
                ACCIDENTAL_SYMBOLS[
                    accidental_class
                ],
            "previous_pitch":
                previous_pitch,
            "natural_pitch":
                natural_pitch,
            "final_pitch":
                new_pitch,
            "note_x":
                round(
                    float(
                        note["center_x"]
                    ),
                    4
                ),
            "note_y":
                round(
                    float(
                        note["center_y"]
                    ),
                    4
                ),
            "accidental_x":
                round(
                    detection_center_x(
                        accidental
                    ),
                    4
                ),
            "accidental_y":
                round(
                    detection_center_y(
                        accidental
                    ),
                    4
                ),
            "horizontal_distance":
                round(
                    candidate[
                        "horizontal_distance"
                    ],
                    4
                ),
            "vertical_distance":
                round(
                    candidate[
                        "vertical_distance"
                    ],
                    4
                ),
            "match_score":
                round(
                    candidate["score"],
                    4
                )
        })

    # --------------------------------------------------------
    # 7. Record unmatched accidentals
    # --------------------------------------------------------

    unmatched_accidentals = []

    for (
        staff_number,
        accidentals
    ) in accidentals_by_staff.items():

        for (
            accidental_index,
            accidental
        ) in enumerate(accidentals):

            accidental_key = (
                staff_number,
                accidental_index
            )

            if (
                accidental_key
                not in used_accidentals
            ):
                unmatched_accidentals.append({
                    "staff_number":
                        staff_number,
                    "class_name":
                        accidental[
                            "class_name"
                        ],
                    "confidence":
                        round(
                            detection_confidence(
                                accidental
                            ),
                            6
                        ),
                    "center_x":
                        round(
                            detection_center_x(
                                accidental
                            ),
                            4
                        ),
                    "center_y":
                        round(
                            detection_center_y(
                                accidental
                            ),
                            4
                        ),
                    "reason":
                        "No valid nearby note found"
                })

    updated_notes.sort(
        key=lambda note: (
            note["staff_number"],
            note["center_x"],
            note["center_y"]
        )
    )

    return {
        "notes":
            updated_notes,

        "raw_detected_accidentals":
            raw_written_accidentals,

        "detected_accidentals":
            written_accidentals,

        "applied_accidentals":
            applied_accidentals,

        "unmatched_accidentals":
            unmatched_accidentals,

        "duplicates_removed":
            duplicates_removed,

        "summary": {
            "raw_detected":
                len(
                    raw_written_accidentals
                ),
            "unique_detected":
                len(
                    written_accidentals
                ),
            "duplicates_removed":
                len(
                    duplicates_removed
                ),
            "successfully_applied":
                len(
                    applied_accidentals
                ),
            "unmatched":
                len(
                    unmatched_accidentals
                )
        }
    }


print("=" * 60)
print("Cell 11 Complete")
print("Strict duplicate filtering created.")
print("Nearby accidentals will no longer be merged.")
print("One accidental can modify only one note.")
print("One note can receive only one accidental.")
print("=" * 60)