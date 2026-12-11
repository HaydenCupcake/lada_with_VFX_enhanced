# SPDX-FileCopyrightText: Lada Authors
# SPDX-License-Identifier: AGPL-3.0

"""Shared bounds for manual restoration and detection memory controls."""

MAX_CLIP_LENGTH_MIN = 20
MAX_CLIP_LENGTH_MAX = 600
MAX_CLIP_LENGTH_DEFAULT = 180

DETECTION_BATCH_SIZE_MIN = 1
DETECTION_BATCH_SIZE_MAX = 8
DETECTION_BATCH_SIZE_DEFAULT = 4


def validate_vram_int(value: object, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"expected an integer from {minimum} to {maximum}")
    return value