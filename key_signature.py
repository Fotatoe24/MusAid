from collections import Counter, defaultdict


FLAT_ORDER = [
    "B", "E", "A", "D", "G", "C", "F"
]

SHARP_ORDER = [
    "F", "C", "G", "D", "A", "E", "B"
]


def split_pitch(pitch):
    if not pitch or pitch == "Unknown":
        return None, None

    return pitch[0], pitch[1:]


def apply_key_signatures(
    recognized_notes,
    group_result,
    detection_result
):
    """
    Detects key signatures per staff.

    If one staff has an isolated different count while most
    staffs agree, the page-wide majority count is used.
    """

    detections = detection_result[
        "detections"
    ]

    staff_groups = group_result[
        "groups"
    ]

    key_symbols = [
        detection
        for detection in detections
        if detection["class_name"] in {
            "keyFlat",
            "keySharp",
            "keyNatural"
        }
    ]

    keys_by_staff = defaultdict(
        list
    )

    for symbol in key_symbols:

        nearest_group = min(
            staff_groups,
            key=lambda group: abs(
                symbol["center_y"]
                - group["staff"]["center_y"]
            )
        )

        keys_by_staff[
            nearest_group["staff_number"]
        ].append(symbol)

    raw_signatures = {}

    for group in staff_groups:

        staff_number = group[
            "staff_number"
        ]

        symbols = keys_by_staff.get(
            staff_number,
            []
        )

        raw_signatures[
            staff_number
        ] = {
            "flat_count": sum(
                symbol["class_name"]
                == "keyFlat"
                for symbol in symbols
            ),

            "sharp_count": sum(
                symbol["class_name"]
                == "keySharp"
                for symbol in symbols
            ),

            "natural_count": sum(
                symbol["class_name"]
                == "keyNatural"
                for symbol in symbols
            )
        }

    flat_counts = [
        info["flat_count"]
        for info in raw_signatures.values()
        if info["flat_count"] > 0
    ]

    sharp_counts = [
        info["sharp_count"]
        for info in raw_signatures.values()
        if info["sharp_count"] > 0
    ]

    majority_flat_count = (
        Counter(
            flat_counts
        ).most_common(1)[0][0]
        if flat_counts
        else 0
    )

    majority_sharp_count = (
        Counter(
            sharp_counts
        ).most_common(1)[0][0]
        if sharp_counts
        else 0
    )

    key_signatures = {}

    for (
        staff_number,
        raw_info
    ) in raw_signatures.items():

        raw_flat_count = raw_info[
            "flat_count"
        ]

        raw_sharp_count = raw_info[
            "sharp_count"
        ]

        corrected_flat_count = (
            raw_flat_count
        )

        corrected_sharp_count = (
            raw_sharp_count
        )

        correction_applied = False

        # Correct only isolated one-symbol disagreements
        if (
            majority_flat_count > 0
            and abs(
                raw_flat_count
                - majority_flat_count
            ) == 1
        ):
            corrected_flat_count = (
                majority_flat_count
            )

            correction_applied = True

        if (
            majority_sharp_count > 0
            and abs(
                raw_sharp_count
                - majority_sharp_count
            ) == 1
        ):
            corrected_sharp_count = (
                majority_sharp_count
            )

            correction_applied = True

        key_signatures[
            staff_number
        ] = {
            "raw_flat_count":
                raw_flat_count,

            "raw_sharp_count":
                raw_sharp_count,

            "flat_count":
                corrected_flat_count,

            "sharp_count":
                corrected_sharp_count,

            "natural_count":
                raw_info[
                    "natural_count"
                ],

            "flattened_letters":
                FLAT_ORDER[
                    :corrected_flat_count
                ],

            "sharpened_letters":
                SHARP_ORDER[
                    :corrected_sharp_count
                ],

            "correction_applied":
                correction_applied
        }

    updated_notes = []

    for note in recognized_notes:

        updated_note = (
            note.copy()
        )

        key_info = (
            key_signatures[
                note["staff_number"]
            ]
        )

        letter, octave = (
            split_pitch(
                note["pitch"]
            )
        )

        final_pitch = (
            note["pitch"]
        )

        accidental_source = (
            "Natural"
        )

        if (
            letter
            in key_info[
                "flattened_letters"
            ]
        ):
            final_pitch = (
                f"{letter}♭{octave}"
            )

            accidental_source = (
                "Key Signature"
            )

        elif (
            letter
            in key_info[
                "sharpened_letters"
            ]
        ):
            final_pitch = (
                f"{letter}♯{octave}"
            )

            accidental_source = (
                "Key Signature"
            )

        updated_note[
            "final_pitch"
        ] = final_pitch

        updated_note[
            "accidental_source"
        ] = accidental_source

        updated_notes.append(
            updated_note
        )

    return {
        "notes":
            updated_notes,

        "key_signatures":
            key_signatures,

        "majority_flat_count":
            majority_flat_count,

        "majority_sharp_count":
            majority_sharp_count
    }