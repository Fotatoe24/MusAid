from pathlib import Path

import cv2


# ============================================================
# BOUNDING BOX HELPERS
# ============================================================

def calculate_iou(
    first,
    second
):
    """
    Calculates intersection-over-union between
    two detection dictionaries.
    """

    x_left = max(
        float(first["x1"]),
        float(second["x1"])
    )

    y_top = max(
        float(first["y1"]),
        float(second["y1"])
    )

    x_right = min(
        float(first["x2"]),
        float(second["x2"])
    )

    y_bottom = min(
        float(first["y2"]),
        float(second["y2"])
    )

    if (
        x_right <= x_left
        or
        y_bottom <= y_top
    ):

        return 0.0

    intersection = (
        x_right - x_left
    ) * (
        y_bottom - y_top
    )

    first_area = max(
        0.0,
        (
            float(first["x2"])
            -
            float(first["x1"])
        )
        *
        (
            float(first["y2"])
            -
            float(first["y1"])
        )
    )

    second_area = max(
        0.0,
        (
            float(second["x2"])
            -
            float(second["x1"])
        )
        *
        (
            float(second["y2"])
            -
            float(second["y1"])
        )
    )

    union = (
        first_area
        +
        second_area
        -
        intersection
    )

    if union <= 0:

        return 0.0

    return (
        intersection
        /
        union
    )


def box_to_detection(
    box,
    model
):
    """
    Converts one Ultralytics bounding box
    into MusAid's normal detection structure.
    """

    class_id = int(
        box.cls.item()
    )

    class_name = model.names[
        class_id
    ]

    detection_confidence = float(
        box.conf.item()
    )

    x1, y1, x2, y2 = (
        box.xyxy[0].tolist()
    )

    return {

        "class_id":
            class_id,

        "class_name":
            class_name,

        "confidence":
            round(
                detection_confidence,
                6
            ),

        "x1":
            round(
                x1,
                4
            ),

        "y1":
            round(
                y1,
                4
            ),

        "x2":
            round(
                x2,
                4
            ),

        "y2":
            round(
                y2,
                4
            ),

        "center_x":
            round(
                (
                    x1
                    +
                    x2
                )
                /
                2,
                4
            ),

        "center_y":
            round(
                (
                    y1
                    +
                    y2
                )
                /
                2,
                4
            ),

        "width":
            round(
                x2
                -
                x1,
                4
            ),

        "height":
            round(
                y2
                -
                y1,
                4
            )
    }


# ============================================================
# CHECK IF RECOVERED NOTEHEAD IS ALREADY PRESENT
# ============================================================

def is_duplicate_notehead(
    candidate,
    existing_detections
):
    """
    Prevents the recovery pass from creating
    duplicates of noteheads already found by
    the normal YOLO pass.
    """

    candidate_x = float(
        candidate[
            "center_x"
        ]
    )

    candidate_y = float(
        candidate[
            "center_y"
        ]
    )

    candidate_width = max(
        1.0,
        float(
            candidate[
                "width"
            ]
        )
    )

    candidate_height = max(
        1.0,
        float(
            candidate[
                "height"
            ]
        )
    )

    for existing in existing_detections:

        existing_class = str(
            existing.get(
                "class_name",
                ""
            )
        ).lower()

        if "notehead" not in existing_class:

            continue

        existing_x = float(
            existing.get(
                "center_x",
                0
            )
        )

        existing_y = float(
            existing.get(
                "center_y",
                0
            )
        )

        x_distance = abs(
            candidate_x
            -
            existing_x
        )

        y_distance = abs(
            candidate_y
            -
            existing_y
        )

        # ----------------------------------------------------
        # SAME PHYSICAL NOTEHEAD
        # ----------------------------------------------------

        if (
            x_distance
            <=
            candidate_width * 0.45
            and
            y_distance
            <=
            candidate_height * 0.45
        ):

            return True

        # ----------------------------------------------------
        # HIGH BOX OVERLAP
        # ----------------------------------------------------

        overlap = calculate_iou(
            candidate,
            existing
        )

        if overlap >= 0.55:

            return True

    return False


# ============================================================
# MAIN SYMBOL DETECTION
# ============================================================

def detect_symbols(
    image_path,
    model,
    confidence=0.25,
    image_size=1024,
    iou_threshold=0.50,
    max_detections=1500
):
    """
    Runs YOLOv8 on one sheet-music image.

    MusAid uses two passes:

    PASS 1:
        Normal YOLO detection.
        Existing behavior remains unchanged.

    PASS 2:
        Conservative notehead recovery.
        Uses higher resolution and lower confidence
        to recover small / stacked chord noteheads.

    Only NOTEHEAD detections from Pass 2 are allowed
    to enter the final result.

    This does NOT modify:
        - staff grouping
        - pitch recognition
        - key signatures
        - accidentals
        - Canon/Vivaldi layout
        - chord popup logic
    """

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image was not found: "
            f"{image_path}"
        )

    image = cv2.imread(
        str(
            image_path
        )
    )

    if image is None:

        raise ValueError(
            f"OpenCV could not read "
            f"the image: "
            f"{image_path}"
        )

    image_height, image_width = (
        image.shape[:2]
    )


    # ========================================================
    # PASS 1
    # NORMAL MUSAID DETECTION
    # ========================================================

    prediction_results = model.predict(

        source=
            str(
                image_path
            ),

        imgsz=
            image_size,

        conf=
            confidence,

        iou=
            iou_threshold,

        max_det=
            max_detections,

        save=
            False,

        verbose=
            False
    )

    if not prediction_results:

        raise RuntimeError(
            "YOLO returned no "
            "prediction result."
        )

    prediction = (
        prediction_results[0]
    )

    detections = []

    for box in prediction.boxes:

        detections.append(
            box_to_detection(
                box,
                model
            )
        )


    # ========================================================
    # PASS 2
    # NOTEHEAD RECOVERY
    # ========================================================
    #
    # WHY:
    #
    # Chord noteheads can be:
    # - extremely close together
    # - partially overlapping
    # - very small
    # - lower confidence than ordinary notes
    #
    # We therefore perform a second pass with:
    #
    # conf = 0.08
    # imgsz >= 1280
    # iou = 0.70
    #
    # Higher IoU means YOLO is less aggressive when deciding
    # that two overlapping boxes represent the same object.
    #
    # IMPORTANT:
    # Only recovered NOTEHEADS are accepted.
    # ========================================================

    recovery_image_size = max(
        1280,
        int(
            image_size
        )
    )

    recovery_results = model.predict(

        source=
            str(
                image_path
            ),

        imgsz=
            recovery_image_size,

        conf=
            0.18,

        iou=
            0.70,

        max_det=
            max_detections,

        save=
            False,

        verbose=
            False
    )

    recovered_noteheads = []

    if recovery_results:

        recovery_prediction = (
            recovery_results[0]
        )

        for box in recovery_prediction.boxes:

            candidate = (
                box_to_detection(
                    box,
                    model
                )
            )

            class_name = str(
                candidate.get(
                    "class_name",
                    ""
                )
            ).lower()

            # ONLY recover noteheads.
            if "notehead" not in class_name:

                continue

            if is_duplicate_notehead(
                candidate,
                detections
            ):

                continue

            recovered_noteheads.append(
                candidate
            )

            detections.append(
                candidate
            )


    # ========================================================
    # FINAL SORTING
    # ========================================================

    detections.sort(

        key=lambda item: (

            item[
                "center_y"
            ],

            item[
                "center_x"
            ]
        )
    )


    # ========================================================
    # DEBUG REPORT
    # ========================================================

    print(
        "   Primary detections:",
        len(
            prediction.boxes
        )
    )

    print(
        "   Recovered noteheads:",
        len(
            recovered_noteheads
        )
    )

    if recovered_noteheads:

        print(
            "   Recovery pass added:"
        )

        for notehead in recovered_noteheads:

            print(
                "      ",
                notehead[
                    "class_name"
                ],
                "| conf=",
                round(
                    float(
                        notehead[
                            "confidence"
                        ]
                    ),
                    3
                ),
                "| x=",
                round(
                    float(
                        notehead[
                            "center_x"
                        ]
                    ),
                    2
                ),
                "| y=",
                round(
                    float(
                        notehead[
                            "center_y"
                        ]
                    ),
                    2
                )
            )


    return {

        "image_path":
            str(
                image_path
            ),

        "image_width":
            image_width,

        "image_height":
            image_height,

        "detection_count":
            len(
                detections
            ),

        "detections":
            detections,

        "recovered_notehead_count":
            len(
                recovered_noteheads
            )
    }