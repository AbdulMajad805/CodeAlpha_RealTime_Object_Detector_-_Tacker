"""
SORT (Simple Online and Realtime Tracking) — pure-Python implementation.
Fixed version: proper ID incrementing, flattened predictions, safe output shape.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter


# ─── Helper: IoU ─────────────────────────────────────────────────────────────

def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    bb_gt   = np.expand_dims(bb_gt,   0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt   = (bb_gt[..., 2]   - bb_gt[..., 0])   * (bb_gt[..., 3]   - bb_gt[..., 1])

    union = area_test + area_gt - intersection
    return intersection / np.maximum(union, 1e-6)


def _box_to_z(box: np.ndarray) -> np.ndarray:
    w  = box[2] - box[0]
    h  = box[3] - box[1]
    cx = box[0] + w / 2.0
    cy = box[1] + h / 2.0
    s  = w * h
    r  = w / float(h) if h > 0 else 1.0
    return np.array([cx, cy, s, r], dtype=float).reshape(4, 1)


def _z_to_box(x: np.ndarray) -> np.ndarray:
    x = np.array(x).flatten()
    w = np.sqrt(abs(x[2] * x[3]))
    h = x[2] / w if w > 0 else 0
    return np.array([
        x[0] - w / 2.0,
        x[1] - h / 2.0,
        x[0] + w / 2.0,
        x[1] + h / 2.0,
    ], dtype=float)


# ─── Single-track Kalman wrapper ─────────────────────────────────────────────

class KalmanBoxTracker:
    _count = 0   # global counter — never reset so IDs always increase

    def __init__(self, bbox: np.ndarray) -> None:
        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1

        self.kf = KalmanFilter(dim_x=8, dim_z=4)

        self.kf.F = np.array([
            [1,0,0,0,1,0,0,0],
            [0,1,0,0,0,1,0,0],
            [0,0,1,0,0,0,1,0],
            [0,0,0,1,0,0,0,1],
            [0,0,0,0,1,0,0,0],
            [0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,1,0],
            [0,0,0,0,0,0,0,1],
        ], dtype=float)

        self.kf.H = np.eye(4, 8)

        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P         *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = _box_to_z(bbox)

        self.time_since_update = 0
        self.history: list[np.ndarray] = []
        self.hits       = 0
        self.hit_streak = 0
        self.age        = 0

    def update(self, bbox: np.ndarray) -> None:
        self.time_since_update = 0
        self.history.clear()
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(_box_to_z(bbox))

    def predict(self) -> np.ndarray:
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        pred = _z_to_box(self.kf.x).flatten()   # always (4,)
        self.history.append(pred)
        return self.history[-1]

    def get_state(self) -> np.ndarray:
        return _z_to_box(self.kf.x).flatten()   # always (4,)


# ─── Hungarian assignment ─────────────────────────────────────────────────────

def associate_detections_to_trackers(
    detections:    np.ndarray,
    trackers:      np.ndarray,
    iou_threshold: float = 0.3,
) -> tuple[np.ndarray, list[int], list[int]]:

    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), list(range(len(detections))), []

    iou_matrix  = iou_batch(detections, trackers)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_indices  = np.stack([row_ind, col_ind], axis=1)

    unmatched_dets = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
    unmatched_trks = [t for t in range(len(trackers))   if t not in matched_indices[:, 1]]

    matched: list[list[int]] = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_dets.append(m[0])
            unmatched_trks.append(m[1])
        else:
            matched.append(m.tolist())

    return (
        np.array(matched, dtype=int) if matched else np.empty((0, 2), dtype=int),
        unmatched_dets,
        unmatched_trks,
    )


# ─── Public SORT tracker ──────────────────────────────────────────────────────

class SORTTracker:
    def __init__(
        self,
        max_age:       int   = 30,
        min_hits:      int   = 1,
        iou_threshold: float = 0.3,
    ) -> None:
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        # NOTE: KalmanBoxTracker._count is NOT reset here
        #       so track IDs always increase across the session

    def update(self, dets: np.ndarray) -> np.ndarray:
        """
        Args:
            dets: (N, 5) array [x1, y1, x2, y2, conf]
                  Pass np.empty((0, 5)) when there are no detections.
        Returns:
            (M, 5) array [x1, y1, x2, y2, track_id]
        """
        self.frame_count += 1

        # Predict existing tracks
        trk_preds = np.zeros((len(self.trackers), 4))
        to_del: list[int] = []
        for i, trk in enumerate(self.trackers):
            pred = trk.predict()
            if np.any(np.isnan(pred)):
                to_del.append(i)
            else:
                trk_preds[i] = pred.flatten()

        for i in reversed(to_del):
            self.trackers.pop(i)
        trk_preds = np.delete(trk_preds, to_del, axis=0)

        det_boxes = dets[:, :4] if len(dets) else np.empty((0, 4))
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            det_boxes, trk_preds, self.iou_threshold
        )

        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :4])

        # Init new tracks for unmatched detections
        for i in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[i, :4]))

        # Collect output, prune dead tracks
        output:    list[list[float]]       = []
        survivors: list[KalmanBoxTracker]  = []

        for trk in self.trackers:
            if trk.time_since_update > self.max_age:
                continue
            survivors.append(trk)
            if trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits:
                state = trk.get_state().flatten()
                output.append([state[0], state[1], state[2], state[3], float(trk.id + 1)])

        self.trackers = survivors

        if not output:
            return np.empty((0, 5))
        return np.array(output, dtype=float).reshape(-1, 5)