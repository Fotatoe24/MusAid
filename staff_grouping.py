# ============================================================
# MUSAID RECOGNITION ENGINE v1
# CELL 5
# STAFF GROUPING
# ============================================================


def merge_staff_fragments(
    staffs,
    center_tolerance_ratio=1.25
):
    """
    Merges staff detections that belong to the same staff.

    Starting from the most confident box, every other box whose
    vertical center lies within center_tolerance_ratio x that
    box's height is treated as a piece of the same staff. The
    merged staff keeps the vertical position of the most
    confident box (the pieces are often shifted up or down) and
    spans the full horizontal range of all its pieces.

    Real staves are separated by at least about one staff
    height, so separate staves are not merged.
    """

    remaining = sorted(
        staffs,
        key=lambda staff:
            -float(
                staff.get(
                    "confidence",
                    0
                )
            )
    )

    merged = []

    while remaining:

        best = remaining.pop(0)

        tolerance = (
            max(float(best["height"]), 1.0)
            *
            center_tolerance_ratio
        )

        pieces = [best]
        kept = []

        for staff in remaining:

            if (
                abs(
                    float(staff["center_y"])
                    -
                    float(best["center_y"])
                )
                <=
                tolerance
            ):

                pieces.append(staff)

            else:

                kept.append(staff)

        remaining = kept

        staff = dict(best)

        staff["x1"] = min(float(piece["x1"]) for piece in pieces)
        staff["x2"] = max(float(piece["x2"]) for piece in pieces)
        staff["y1"] = min(float(piece["y1"]) for piece in pieces)
        staff["y2"] = max(float(piece["y2"]) for piece in pieces)
        staff["width"] = staff["x2"] - staff["x1"]
        staff["height"] = staff["y2"] - staff["y1"]
        staff["center_x"] = (staff["x1"] + staff["x2"]) / 2.0
        staff["center_y"] = (staff["y1"] + staff["y2"]) / 2.0
        staff["merged_pieces"] = len(pieces)

        merged.append(staff)

    if len(merged) < len(staffs):

        print(
            f"Merged {len(staffs)} staff detections "
            f"into {len(merged)} staves."
        )

    return sorted(
        merged,
        key=lambda staff:
            staff["center_y"]
    )


def build_staff_groups(detection_result):
    """
    Builds staff groups using one-to-one staff/clef matching.

    Improvements:
    ------------------------------------------------------------
    1. False staff detections without a reasonable clef match
       are discarded.

    2. Noteheads close to a staff are accepted normally.

    3. Noteheads far above/below a staff are accepted only when
       a real detected ledger line exists near that notehead.

       This helps reject note symbols from tempo markings such as:

           Largo  ♩ = 56

       while keeping real high/low ledger-line notes.
    """

    detections = detection_result[
        "detections"
    ]


    # ========================================================
    # COLLECT DETECTIONS
    # ========================================================

    detected_staffs = sorted(
        [
            detection
            for detection in detections
            if detection[
                "class_name"
            ] == "staff"
        ],
        key=lambda detection:
            detection[
                "center_y"
            ]
    )


    clefs = sorted(
        [
            detection
            for detection in detections
            if detection[
                "class_name"
            ]
            in {
                "clefG",
                "clefF"
            }
        ],
        key=lambda detection:
            detection[
                "center_y"
            ]
    )


    noteheads = sorted(
        [
            detection
            for detection in detections
            if (
                "notehead"
                in detection[
                    "class_name"
                ].lower()
            )
        ],
        key=lambda detection: (
            detection[
                "center_y"
            ],
            detection[
                "center_x"
            ]
        )
    )


    # ========================================================
    # LEDGER LINES
    # ========================================================

    ledger_lines = sorted(
        [
            detection
            for detection in detections
            if detection[
                "class_name"
            ].lower()
            ==
            "ledgerline"
        ],
        key=lambda detection: (
            detection[
                "center_y"
            ],
            detection[
                "center_x"
            ]
        )
    )


    if not detected_staffs:

        raise ValueError(
            "No staff detections were found."
        )


    # Some models return one staff as several overlapping,
    # shifted pieces. Merge them so each staff appears once.
    detected_staffs = merge_staff_fragments(
        detected_staffs
    )


    if not clefs:

        raise ValueError(
            "No treble or bass clefs were found."
        )


    # ========================================================
    # MATCH EACH CLEF TO ONE STAFF
    # ========================================================

    unused_staffs = (
        detected_staffs.copy()
    )

    matched_pairs = []


    # Most confident clefs first. A clef whose nearest staff
    # already has a clef is a duplicate detection of that clef
    # (or a stray mark), so it must not claim another staff.
    for clef in sorted(
        clefs,
        key=lambda detection:
            -float(
                detection.get(
                    "confidence",
                    0
                )
            )
    ):

        if not unused_staffs:

            break


        nearest_overall = min(
            detected_staffs,
            key=lambda staff:
                abs(
                    staff["center_y"]
                    -
                    clef["center_y"]
                )
        )

        if nearest_overall not in unused_staffs:

            continue


        nearest_staff = min(
            unused_staffs,
            key=lambda staff:
                abs(
                    staff[
                        "center_y"
                    ]
                    -
                    clef[
                        "center_y"
                    ]
                )
        )


        distance = abs(
            nearest_staff[
                "center_y"
            ]
            -
            clef[
                "center_y"
            ]
        )


        maximum_distance = max(
            nearest_staff[
                "height"
            ]
            *
            2.5,
            20.0
        )


        if (
            distance
            <=
            maximum_distance
        ):

            matched_pairs.append({

                "staff":
                    nearest_staff,

                "clef":
                    clef

            })


            unused_staffs.remove(
                nearest_staff
            )


    if not matched_pairs:

        raise ValueError(
            "No valid staff-clef pairs could be created."
        )


    matched_pairs.sort(
        key=lambda pair:
            pair[
                "staff"
            ][
                "center_y"
            ]
    )


    # ========================================================
    # BUILD STAFF GROUPS
    # ========================================================

    staff_groups = []


    for index, pair in enumerate(
        matched_pairs,
        start=1
    ):

        staff = pair[
            "staff"
        ]


        staff_height = max(
            float(
                staff[
                    "height"
                ]
            ),
            1.0
        )


        # Approximate distance between two adjacent staff lines.
        estimated_spacing = (
            staff_height
            /
            4.0
        )


        staff_top = (
            float(
                staff[
                    "center_y"
                ]
            )
            -
            staff_height
            /
            2.0
        )


        staff_bottom = (
            float(
                staff[
                    "center_y"
                ]
            )
            +
            staff_height
            /
            2.0
        )


        # ----------------------------------------------------
        # NORMAL NOTE REGION
        # ----------------------------------------------------
        #
        # Notes up to about 2 staff spaces outside the staff
        # are accepted without requiring a detected ledger line.
        #
        # This covers common notes just above/below the staff.
        # ----------------------------------------------------

        normal_allowance = max(
            estimated_spacing
            *
            2.0,
            18.0
        )


        normal_top = (
            staff_top
            -
            normal_allowance
        )


        normal_bottom = (
            staff_bottom
            +
            normal_allowance
        )


        # ----------------------------------------------------
        # EXTENDED LEDGER REGION
        # ----------------------------------------------------
        #
        # Farther notes are still possible, but they must have
        # evidence of a ledger line.
        # ----------------------------------------------------

        ledger_allowance = max(
            estimated_spacing
            *
            5.0,
            staff_height
            *
            1.15,
            30.0
        )


        extended_top = (
            staff_top
            -
            ledger_allowance
        )


        extended_bottom = (
            staff_bottom
            +
            ledger_allowance
        )


        staff_groups.append({

            "staff_number":
                index,

            "staff":
                staff,

            "clef":
                pair[
                    "clef"
                ],

            "noteheads":
                [],

            "_staff_height":
                staff_height,

            "_estimated_spacing":
                estimated_spacing,

            "_staff_top":
                staff_top,

            "_staff_bottom":
                staff_bottom,

            "_normal_top":
                normal_top,

            "_normal_bottom":
                normal_bottom,

            "_extended_top":
                extended_top,

            "_extended_bottom":
                extended_bottom

        })


    # ========================================================
    # HELPER:
    # IS THERE A LEDGER LINE NEAR THIS NOTE?
    # ========================================================

    def has_nearby_ledger_line(
        note,
        group
    ):

        note_x = float(
            note[
                "center_x"
            ]
        )

        note_y = float(
            note[
                "center_y"
            ]
        )


        spacing = group[
            "_estimated_spacing"
        ]


        # A ledger line should be horizontally close to the
        # notehead and vertically near its pitch position.

        maximum_y_distance = max(
            spacing
            *
            1.35,
            10.0
        )


        for ledger in ledger_lines:

            ledger_x = float(
                ledger[
                    "center_x"
                ]
            )

            ledger_y = float(
                ledger[
                    "center_y"
                ]
            )


            ledger_width = max(
                float(
                    ledger.get(
                        "width",
                        0.0
                    )
                ),
                spacing
            )


            # Allow a little horizontal tolerance because the
            # detector's ledger-line box can be slightly offset.

            horizontal_tolerance = max(
                spacing
                *
                1.5,
                ledger_width
                *
                0.75,
                14.0
            )


            x_close = (
                abs(
                    note_x
                    -
                    ledger_x
                )
                <=
                horizontal_tolerance
            )


            y_close = (
                abs(
                    note_y
                    -
                    ledger_y
                )
                <=
                maximum_y_distance
            )


            if (
                x_close
                and
                y_close
            ):

                return True


        return False


    # ========================================================
    # ASSIGN NOTEHEADS
    # ========================================================

    assigned_noteheads = []

    rejected_noteheads = []

    rejected_reasons = []

    rescued_without_ledger = []


    for note in noteheads:

        note_y = float(
            note[
                "center_y"
            ]
        )


        # ----------------------------------------------------
        # First find staffs whose full extended region contains
        # this note.
        # ----------------------------------------------------

        possible_groups = [
            group
            for group in staff_groups
            if (
                group[
                    "_extended_top"
                ]
                <=
                note_y
                <=
                group[
                    "_extended_bottom"
                ]
            )
        ]


        if not possible_groups:

            rejected_noteheads.append(
                note
            )

            rejected_reasons.append(
                "outside all staff zones"
            )

            continue


        # ----------------------------------------------------
        # Pick nearest staff.
        # ----------------------------------------------------

        nearest_group = min(
            possible_groups,
            key=lambda group:
                abs(
                    note_y
                    -
                    float(
                        group[
                            "staff"
                        ][
                            "center_y"
                        ]
                    )
                )
        )


        # ----------------------------------------------------
        # NORMAL REGION
        #
        # Accept immediately.
        # ----------------------------------------------------

        if (
            nearest_group[
                "_normal_top"
            ]
            <=
            note_y
            <=
            nearest_group[
                "_normal_bottom"
            ]
        ):

            nearest_group[
                "noteheads"
            ].append(
                note
            )

            assigned_noteheads.append(
                note
            )

            continue


        # ----------------------------------------------------
        # EXTENDED REGION
        #
        # This note is far enough away that a real score should
        # normally require at least one ledger line.
        # ----------------------------------------------------

        if has_nearby_ledger_line(
            note,
            nearest_group
        ):

            nearest_group[
                "noteheads"
            ].append(
                note
            )

            assigned_noteheads.append(
                note
            )

            continue


        # ----------------------------------------------------
        # NO LEDGER EVIDENCE — HIGH-CONFIDENCE RESCUE
        # ----------------------------------------------------
        #
        # Some real ledger notes are detected very confidently even
        # when YOLO fails to detect the tiny ledger-line segment.
        #
        # Rescue those notes only when ALL of these are true:
        #
        #   1. notehead confidence is high (>= 0.80)
        #   2. the note is still inside this staff's extended zone
        #   3. it is not excessively far from the five-line staff
        #
        # This keeps genuine high/low notes in difficult scans while
        # preserving the Czardas tempo-marking protection.
        # ----------------------------------------------------

        note_confidence = float(
            note.get(
                "confidence",
                0.0
            )
        )

        spacing = nearest_group[
            "_estimated_spacing"
        ]

        staff_top = nearest_group[
            "_staff_top"
        ]

        staff_bottom = nearest_group[
            "_staff_bottom"
        ]

        if note_y < staff_top:
            distance_outside_staff = (
                staff_top
                -
                note_y
            )
        elif note_y > staff_bottom:
            distance_outside_staff = (
                note_y
                -
                staff_bottom
            )
        else:
            distance_outside_staff = 0.0

        # ====================================================
        # DIRECTION-AWARE RESCUE
        # ====================================================
        #
        # LOWER ledger notes need a little more tolerance because
        # camera/photos often fail to detect the short ledger line.
        #
        # ABOVE the staff we stay stricter so tempo/metronome notes
        # such as the Czardas quarter-note symbol do not return.
        # ====================================================

        class_name_lower = str(
            note.get(
                "class_name",
                ""
            )
        ).lower()

        is_half_note = (
            "noteheadhalf"
            in class_name_lower
        )

        is_below_staff = (
            note_y
            >
            staff_bottom
        )

        is_above_staff = (
            note_y
            <
            staff_top
        )

        rescue_note = False

        # ----------------------------------------------------
        # LOWER NOTES
        # ----------------------------------------------------
        if is_below_staff:

            # Strong black/filled noteheads:
            # rescue with a slightly lower confidence threshold.
            if (
                note_confidence >= 0.75
                and
                distance_outside_staff
                <=
                max(
                    spacing * 3.0,
                    24.0
                )
            ):

                rescue_note = True

            # Half-note heads are often detected with noticeably
            # lower confidence in piano/camera material.
            #
            # We allow them farther below the staff, but ONLY for
            # the half-note class. This is intentionally separate
            # from the stricter rule above the staff.
            elif (
                is_half_note
                and
                note_confidence >= 0.30
                and
                distance_outside_staff
                <=
                max(
                    spacing * 4.5,
                    30.0
                )
            ):

                rescue_note = True

        # ----------------------------------------------------
        # UPPER NOTES
        # ----------------------------------------------------
        elif is_above_staff:

            # Keep the stricter original protection above the staff
            # so tempo/metronome note symbols remain rejected.
            if (
                note_confidence >= 0.80
                and
                distance_outside_staff
                <=
                max(
                    spacing * 3.5,
                    24.0
                )
            ):

                rescue_note = True

        if rescue_note:

            nearest_group[
                "noteheads"
            ].append(
                note
            )

            assigned_noteheads.append(
                note
            )

            rescued_without_ledger.append(
                note
            )

            continue

        # ----------------------------------------------------
        # STILL NO RELIABLE STAFF EVIDENCE
        # ----------------------------------------------------

        rejected_noteheads.append(
            note
        )

        rejected_reasons.append(
            "far from staff with no nearby ledger line"
        )


    # ========================================================
    # SORT LEFT → RIGHT
    # ========================================================

    for group in staff_groups:

        group[
            "noteheads"
        ].sort(
            key=lambda note:
                note[
                    "center_x"
                ]
        )


    assigned_count = sum(
        len(
            group[
                "noteheads"
            ]
        )
        for group
        in staff_groups
    )


    # ========================================================
    # DEBUG OUTPUT
    # ========================================================

    print()

    print(
        "=" * 65
    )

    print(
        "STAFF NOTEHEAD FILTER + LEDGER VALIDATION"
    )

    print(
        "=" * 65
    )


    print(
        "Raw noteheads:",
        len(
            noteheads
        )
    )


    print(
        "Ledger lines detected:",
        len(
            ledger_lines
        )
    )


    print(
        "Assigned to staffs:",
        assigned_count
    )


    print(
        "Rejected:",
        len(
            rejected_noteheads
        )
    )

    print(
        "High-confidence notes rescued without ledger lines:",
        len(
            rescued_without_ledger
        )
    )


    for group in staff_groups:

        print()

        print(
            f"Staff "
            f"{group['staff_number']}"
        )


        print(
            "   Center Y:",
            round(
                float(
                    group[
                        "staff"
                    ][
                        "center_y"
                    ]
                ),
                2
            )
        )


        print(
            "   Spacing:",
            round(
                group[
                    "_estimated_spacing"
                ],
                2
            )
        )


        print(
            "   Normal zone:",
            (
                round(
                    group[
                        "_normal_top"
                    ],
                    2
                ),
                round(
                    group[
                        "_normal_bottom"
                    ],
                    2
                )
            )
        )


        print(
            "   Extended ledger zone:",
            (
                round(
                    group[
                        "_extended_top"
                    ],
                    2
                ),
                round(
                    group[
                        "_extended_bottom"
                    ],
                    2
                )
            )
        )


        print(
            "   Assigned notes:",
            len(
                group[
                    "noteheads"
                ]
            )
        )


    if rescued_without_ledger:

        print()

        print(
            "Rescued high-confidence noteheads without ledger lines:"
        )

        for note in rescued_without_ledger:

            print(
                "   ",
                note[
                    "class_name"
                ],
                "| conf=",
                round(
                    float(
                        note.get(
                            "confidence",
                            0.0
                        )
                    ),
                    3
                ),
                "| x=",
                round(
                    float(
                        note[
                            "center_x"
                        ]
                    ),
                    2
                ),
                "| y=",
                round(
                    float(
                        note[
                            "center_y"
                        ]
                    ),
                    2
                )
            )


    if rejected_noteheads:

        print()

        print(
            "Rejected notehead candidates:"
        )


        for index, note in enumerate(
            rejected_noteheads
        ):

            reason = (
                rejected_reasons[
                    index
                ]
            )


            print(
                "   ",
                note[
                    "class_name"
                ],
                "| conf=",
                round(
                    float(
                        note.get(
                            "confidence",
                            0.0
                        )
                    ),
                    3
                ),
                "| x=",
                round(
                    float(
                        note[
                            "center_x"
                        ]
                    ),
                    2
                ),
                "| y=",
                round(
                    float(
                        note[
                            "center_y"
                        ]
                    ),
                    2
                ),
                "|",
                reason
            )


    print(
        "=" * 65
    )

    print()


    # ========================================================
    # REMOVE INTERNAL GEOMETRY
    # ========================================================

    internal_keys = [

        "_staff_height",
        "_estimated_spacing",
        "_staff_top",
        "_staff_bottom",
        "_normal_top",
        "_normal_bottom",
        "_extended_top",
        "_extended_bottom"

    ]


    for group in staff_groups:

        for key in internal_keys:

            group.pop(
                key,
                None
            )


    # ========================================================
    # RETURN
    # ========================================================

    return {

        "staffs": [
            group[
                "staff"
            ]
            for group
            in staff_groups
        ],


        "clefs": [
            group[
                "clef"
            ]
            for group
            in staff_groups
        ],


        "noteheads":
            assigned_noteheads,


        "groups":
            staff_groups,


        "raw_staff_count":
            len(
                detected_staffs
            ),


        "retained_staff_count":
            len(
                staff_groups
            ),


        "discarded_staff_count":
            (
                len(
                    detected_staffs
                )
                -
                len(
                    staff_groups
                )
            ),


        "raw_notehead_count":
            len(
                noteheads
            ),


        "assigned_notehead_count":
            assigned_count,


        "rejected_notehead_count":
            len(
                rejected_noteheads
            ),


        "rejected_noteheads":
            rejected_noteheads

    }