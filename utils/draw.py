"""
Drawing helpers — bounding boxes, labels, info panel.
"""

import cv2
import numpy as np
from .colors import get_color_for_id


def draw_bounding_boxes(
    frame: np.ndarray,
    tracks: np.ndarray,
    track_labels: dict[int, str],
) -> np.ndarray:
    """
    Draw a rounded bounding box + label badge for each active track.

    Args:
        frame        : BGR image (modified in-place).
        tracks       : Array of shape (N, 5) = [x1, y1, x2, y2, track_id].
        track_labels : Mapping {track_id: class_name}.
    """
    for trk in tracks:
        x1, y1, x2, y2, tid = int(trk[0]), int(trk[1]), int(trk[2]), int(trk[3]), int(trk[4])
        label = track_labels.get(tid, "object")
        color = get_color_for_id(tid)

        # ── Main bounding box ──────────────────────────────────────────────
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ── Corner accents ─────────────────────────────────────────────────
        accent_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
        thickness = 3
        for (sx, sy, dx, dy) in [
            (x1, y1, 1,  1), (x2, y1, -1,  1),
            (x1, y2, 1, -1), (x2, y2, -1, -1),
        ]:
            cv2.line(frame, (sx, sy), (sx + dx * accent_len, sy), color, thickness)
            cv2.line(frame, (sx, sy), (sx, sy + dy * accent_len), color, thickness)

        # ── Label badge ────────────────────────────────────────────────────
        badge_text = f"#{tid}  {label}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        font_thickness = 1
        (tw, th), baseline = cv2.getTextSize(badge_text, font, font_scale, font_thickness)

        badge_x1 = x1
        badge_y1 = max(y1 - th - baseline - 8, 0)
        badge_x2 = x1 + tw + 12
        badge_y2 = y1

        # Semi-transparent fill
        overlay = frame.copy()
        cv2.rectangle(overlay, (badge_x1, badge_y1), (badge_x2, badge_y2), color, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        cv2.putText(
            frame, badge_text,
            (badge_x1 + 6, badge_y2 - baseline - 2),
            font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA,
        )

    return frame


def draw_info_panel(
    frame: np.ndarray,
    fps: float,
    num_detections: int,
    num_tracks: int,
    frame_idx: int,
) -> np.ndarray:
    """
    Overlay a dark HUD panel in the top-left corner.
    """
    h, w = frame.shape[:2]
    panel_w, panel_h = 240, 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        (f"FPS    : {fps:5.1f}", (0, 220, 120)),
        (f"Detects: {num_detections:3d}",  (0, 180, 255)),
        (f"Tracks : {num_tracks:3d}",  (255, 180, 0)),
        (f"Frame  : {frame_idx:5d}", (200, 200, 200)),
    ]
    for i, (text, color) in enumerate(lines):
        cv2.putText(
            frame, text,
            (12, 22 + i * 22),
            font, 0.52, color, 1, cv2.LINE_AA,
        )

    return frame