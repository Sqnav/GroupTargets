"""Causal detection experiment; current-image evidence only, never GT input.

This module does not replace the production detector or identity association.
It replays frozen candidates with fixed thresholds and keeps track predictions
internally: an extrapolated box is never emitted as a measured detection.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TrackerConfig:
    high_threshold: float = .8
    low_threshold: float = .3
    recover_low: bool = True
    require_roi_for_low: bool = True
    low_roi_cosine: float = .7
    max_missed: int = 2
    initial_radius_factor: float = 2.
    min_radius_px: float = 16.
    radius_box_diagonals: float = 1.
    max_size_ratio: float = 2.5
    confirmation_frames: int = 2

    def __post_init__(self):
        if not 0 <= self.low_threshold <= self.high_threshold <= 1:
            raise ValueError('Invalid confidence thresholds')
        if self.max_missed < 0 or self.initial_radius_factor < 1:
            raise ValueError('Invalid tracking history or initial distance gate')
        if self.confirmation_frames < 2 or not -1 <= self.low_roi_cosine <= 1:
            raise ValueError('Invalid confirmation or appearance threshold')


def _center_size(box):
    return (box[:2] + box[2:]) * .5, box[2:] - box[:2]


def _unit(vector):
    if vector is None:
        return None
    norm = float(np.linalg.norm(vector))
    return None if norm <= 1.e-12 else vector / norm


class CausalDetectionManager:
    """Persistent image-space tracks with high-then-low candidate assignment.

    ``update(boxes, scores, frame_index, roi=None)`` accepts only current-frame
    detector outputs. ROI arrays align with the input boxes. Two consecutive
    high-score observations establish a track. Low-score observations may
    recover an established track, but never start or confirm a new track.
    """

    def __init__(self, config=None):
        self.config = config or TrackerConfig()
        self.tracks = {}
        self.next_id = 1
        self.last_frame = None

    def configuration(self):
        return dict(asdict(self.config), method='causal_candidate_recovery_experiment_v1',
                    background_motion_compensation=False, labels_used=False,
                    lookahead_frames=0, prediction_only_detections=False)

    def _pairs(self, track_ids, indices, boxes, roi, frame_index, low=False):
        if not track_ids or not len(indices):
            return [], {}
        costs = np.full((len(track_ids), len(indices)), 1.e6)
        appearance = {}
        for a, identity in enumerate(track_ids):
            track = self.tracks[identity]
            center, size = _center_size(track['box'])
            gap = frame_index - track['last_frame']
            predicted = center + track['velocity'] * gap
            factor = self.config.initial_radius_factor if track['hits'] == 1 else 1.
            for b, index in enumerate(indices):
                current, current_size = _center_size(boxes[index])
                ratio = np.maximum(size / current_size, current_size / size).max()
                radius = max(self.config.min_radius_px, self.config.radius_box_diagonals *
                             max(np.linalg.norm(size), np.linalg.norm(current_size)))
                distance = float(np.linalg.norm(predicted - current))
                if ratio > self.config.max_size_ratio or distance > radius * factor:
                    continue
                cosine = None
                if low:
                    template = track['appearance']
                    candidate = _unit(roi[index]) if roi is not None else None
                    if template is not None and candidate is not None:
                        cosine = float(np.clip(np.dot(template, candidate), -1., 1.))
                        if cosine < self.config.low_roi_cosine:
                            continue
                    elif self.config.require_roi_for_low:
                        continue
                costs[a, b] = distance / radius + .25 * np.abs(np.log(size / current_size)).sum()
                appearance[(a, b)] = cosine
        left, right = linear_sum_assignment(costs)
        pairs = []
        evidence = {}
        for a, b in zip(left, right):
            if costs[a, b] >= 1.e6:
                continue
            identity, index = track_ids[a], int(indices[b])
            pairs.append((identity, index))
            evidence[index] = dict(cost=float(costs[a, b]),
                                   roi_cosine=appearance.get((a, b)),
                                   previous_frame_index=self.tracks[identity]['last_frame'])
        return pairs, evidence

    def _observe(self, identity, index, boxes, scores, roi, frame_index, high):
        track = self.tracks[identity]
        old_center, _ = _center_size(track['box'])
        center, _ = _center_size(boxes[index])
        gap = frame_index - track['last_frame']
        if track['hits']:
            track['velocity'] = (center - old_center) / gap
        previous_high = track['last_high_frame']
        if high:
            track['consecutive_high'] = track['consecutive_high'] + 1 if previous_high == frame_index - 1 else 1
            track['last_high_frame'] = frame_index
            track['established'] |= track['consecutive_high'] >= self.config.confirmation_frames
            feature = _unit(roi[index]) if roi is not None else None
            if feature is not None:
                track['appearance'] = feature.copy()
        else:
            track['consecutive_high'] = 0
        track.update(box=boxes[index].copy(), score=float(scores[index]),
                     last_frame=frame_index, hits=track['hits'] + 1)

    def _new_track(self, index, boxes, scores, roi, frame_index):
        identity = self.next_id
        self.next_id += 1
        feature = _unit(roi[index]) if roi is not None else None
        self.tracks[identity] = dict(box=boxes[index].copy(), score=float(scores[index]),
            velocity=np.zeros(2), hits=1, last_frame=frame_index, last_high_frame=frame_index,
            consecutive_high=1, established=False,
            appearance=feature.copy() if feature is not None else None)
        return identity

    def update(self, boxes, scores, frame_index, roi=None):
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        frame_index = int(frame_index)
        if len(boxes) != len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError('Invalid current-frame boxes or scores')
        if np.any(boxes[:, 2:] <= boxes[:, :2]) or np.any((scores < 0) | (scores > 1)):
            raise ValueError('Invalid box sizes or score range')
        if self.last_frame is not None and frame_index <= self.last_frame:
            raise ValueError('Frame indices must increase strictly within an episode')
        if roi is not None:
            roi = np.asarray(roi, dtype=np.float64)
            if roi.ndim != 2 or len(roi) != len(boxes) or not np.isfinite(roi).all():
                raise ValueError('ROI features must be finite and align with current-frame boxes')
        # max_missed=2 allows a current measurement after two absent frames.
        expired = [identity for identity, track in self.tracks.items()
                   if frame_index - track['last_frame'] > self.config.max_missed + 1]
        for identity in expired:
            del self.tracks[identity]
        existing_ids = sorted(self.tracks)
        established = {identity for identity in existing_ids if self.tracks[identity]['established']}
        high = np.flatnonzero(scores >= self.config.high_threshold)
        low = np.flatnonzero((scores >= self.config.low_threshold) & (scores < self.config.high_threshold))
        high_pairs, evidence = self._pairs(existing_ids, high, boxes, roi, frame_index)
        matched_ids = {identity for identity, _ in high_pairs}
        matched_high = {index for _, index in high_pairs}
        low_pairs = []
        if self.config.recover_low:
            eligible = sorted(established - matched_ids)
            low_pairs, low_evidence = self._pairs(eligible, low, boxes, roi, frame_index, low=True)
            evidence.update(low_evidence)
            matched_ids.update(identity for identity, _ in low_pairs)
        # Count is a transient surplus check, never a fixed initial membership.
        all_established_covered = bool(established) and established.issubset(matched_ids)
        assignment = {index: identity for identity, index in high_pairs + low_pairs}
        for identity, index in high_pairs:
            self._observe(identity, index, boxes, scores, roi, frame_index, high=True)
        for identity, index in low_pairs:
            self._observe(identity, index, boxes, scores, roi, frame_index, high=False)
        for index in high:
            index = int(index)
            if index not in matched_high:
                assignment[index] = self._new_track(index, boxes, scores, roi, frame_index)
                evidence[index] = dict(cost=None, roi_cosine=None, previous_frame_index=None)
        keep, withheld = [], []
        for index in high:
            index = int(index)
            track = self.tracks[assignment[index]]
            if all_established_covered and not track['established']:
                withheld.append(index)
            else:
                keep.append(index)
        low_indices = {index for _, index in low_pairs}
        keep.extend(sorted(low_indices))
        # Preserve original candidate order, rather than track or score order.
        keep = sorted(keep)
        detections = []
        for index in keep:
            identity = assignment[index]
            source = 'current_image_low_score' if index in low_indices else 'current_image_high_score'
            detections.append(dict(bbox_xyxy=boxes[index].tolist(), detection_score=float(scores[index]),
                input_index=index, track_id=identity, source=source,
                track_status='confirmed' if self.tracks[identity]['established'] else 'tentative',
                association=dict(evidence[index], current_image_evidence=True,
                                 recovered_low_score=index in low_indices)))
        observed_ids = set(assignment.values())
        self.last_frame = frame_index
        return dict(boxes=boxes[keep].copy(), scores=scores[keep].copy(),
            input_indices=np.asarray(keep, dtype=np.int64),
            track_ids=np.asarray([assignment[index] for index in keep], dtype=np.int64),
            sources=[row['source'] for row in detections], detections=detections,
            diagnostics=dict(input_high_count=len(high), input_low_count=len(low),
                recovered_low_count=len(low_pairs), withheld_high_count=len(withheld),
                withheld_input_indices=withheld, live_tracks=len(self.tracks),
                unmatched_tracks=len(set(self.tracks) - observed_ids), expired_tracks=len(expired),
                established_tracks=sum(track['established'] for track in self.tracks.values()),
                all_established_matched=all_established_covered,
                prediction_only_detections=0))


def self_check():
    """Small causal invariants using synthetic boxes, without labels or images."""
    roi = np.asarray([[1., 0.]])
    box = np.asarray([[10., 10., 30., 30.]])
    tracker = CausalDetectionManager()
    first = tracker.update(box, [.95], 0, roi)
    second = tracker.update(box + [2, 0, 2, 0], [.95], 1, roi)
    identity = int(first['track_ids'][0])
    assert int(second['track_ids'][0]) == identity
    recovered = tracker.update(box + [4, 0, 4, 0], [.5], 2, roi)
    assert recovered['sources'] == ['current_image_low_score']
    assert int(recovered['track_ids'][0]) == identity
    absent = tracker.update(np.empty((0, 4)), [], 3, np.empty((0, 2)))
    assert not len(absent['detections']) and absent['diagnostics']['unmatched_tracks'] == 1
    wrong_appearance = tracker.update(box + [8, 0, 8, 0], [.5], 4, -roi)
    assert not len(wrong_appearance['detections'])
    returned = tracker.update(box + [10, 0, 10, 0], [.95], 5, roi)
    assert int(returned['track_ids'][0]) == identity
    new_box = box + [200, 0, 200, 0]
    waiting = tracker.update(np.vstack((box + [12, 0, 12, 0], new_box)), [.95, .95], 6,
                             np.vstack((roi, roi)))
    assert len(waiting['detections']) == 1 and waiting['diagnostics']['withheld_high_count'] == 1
    confirmed = tracker.update(np.vstack((box + [14, 0, 14, 0], new_box)), [.95, .95], 7,
                               np.vstack((roi, roi)))
    assert len(confirmed['detections']) == 2
    low_only = CausalDetectionManager().update(box, [.5], 0, roi)
    assert not low_only['detections'] and low_only['diagnostics']['live_tracks'] == 0
    high_only = CausalDetectionManager(TrackerConfig(recover_low=False))
    high_only.update(box, [.95], 0)
    high_only.update(box, [.95], 1)
    assert not high_only.update(box, [.5], 2)['detections']
    initial = CausalDetectionManager(TrackerConfig(recover_low=False))
    initial.update(box, [.95], 0)
    fast = initial.update(box + [40, 0, 40, 0], [.95], 1)
    assert int(fast['track_ids'][0]) == 1  # 40px exceeds normal 28.3px gate.
    continued = initial.update(box + [80, 0, 80, 0], [.95], 2)
    assert int(continued['track_ids'][0]) == 1
    stale = initial.update(box + [240, 0, 240, 0], [.95], 6)
    assert int(stale['track_ids'][0]) != 1 and stale['diagnostics']['expired_tracks'] == 1
    return dict(status='passed', checks=['past_only', 'low_requires_established_track',
        'appearance_gate', 'two_frame_gap_recovery', 'no_prediction_as_detection',
        'new_member_confirmation', 'high_only_control', 'initial_velocity_unknown_gate',
        'expired_track_cannot_recover'])


if __name__ == '__main__':
    import json
    print(json.dumps(self_check()))
