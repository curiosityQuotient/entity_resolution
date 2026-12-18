from __future__ import annotations

from .models import Mention

SAMPLE_MENTIONS: list[Mention] = [
    Mention(
        "m1",
        "Dr. A. Patel",
        "PERSON",
        "doc_1",
        "Dr. A. Patel led the site safety review in March.",
    ),
    Mention(
        "m2",
        "Ananya Patel",
        "PERSON",
        "doc_4",
        "Lead investigator Ananya Patel signed off on the pathway assessment.",
    ),
    Mention(
        "m3",
        "North Basin",
        "LOCATION",
        "doc_1",
        "Runoff entered the North Basin adjacent to the rail spur.",
    ),
    Mention(
        "m4",
        "north basin",
        "LOCATION",
        "doc_2",
        "Sampling near the north basin showed elevated turbidity.",
    ),
    Mention(
        "m5",
        "Apex Works",
        "ORG",
        "doc_3",
        "Apex Works operated the original treatment plant until 2018.",
    ),
]
