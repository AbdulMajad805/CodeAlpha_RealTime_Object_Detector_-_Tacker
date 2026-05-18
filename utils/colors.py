"""
Deterministic per-ID colors using HSV wheel — every ID gets a unique, vivid color.
"""

import colorsys


def get_color_for_id(track_id: int) -> tuple[int, int, int]:
    """
    Returns a BGR color tuple for a given track ID.
    Colors are evenly distributed on the hue wheel, fully saturated.
    """
    golden_ratio_conjugate = 0.618033988749895
    hue = (track_id * golden_ratio_conjugate) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))   # OpenCV uses BGR