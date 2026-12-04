"""Past-only identities for retained detections; no labels or extra filtering."""
import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from .temporal_filter import centers, warp


INITIAL_RADIUS_FACTOR = 2.


class IdentityTracker:
    def __init__(self, config, max_missed=2, initial_radius_factor=INITIAL_RADIUS_FACTOR):
        if not np.isfinite(initial_radius_factor) or initial_radius_factor < 1:
            raise ValueError('Initial search radius factor must be finite and >= 1')
        self.config = config
        self.max_missed = max_missed
        self.initial_radius_factor = float(initial_radius_factor)
        self.tracks = {}
        self.next_id = 1

    def _costs(self, ids, rows):
        costs = np.full((len(ids), len(rows)), 1.e6)
        if not ids or not rows:
            return costs
        left, left_size = centers([self.tracks[i]['prediction'] for i in ids])
        right, right_size = centers(rows)
        radius = np.maximum(self.config['min_radius_px'], self.config['radius_box_diagonals'] *
            np.maximum(np.linalg.norm(left_size, axis=1)[:, None], np.linalg.norm(right_size, axis=1)[None]))
        distance = np.linalg.norm(left[:, None] - right[None], axis=2)
        ratio = np.maximum(left_size[:, None] / right_size[None], right_size[None] / left_size[:, None])
        # A single observation cannot provide velocity. Relax only its distance gate;
        # after the first successful association, the normal gate applies again.
        factors = np.asarray([self.initial_radius_factor if self.tracks[i]['hits'] == 1 else 1. for i in ids])
        allowed = (ratio.max(axis=2) <= self.config['max_size_ratio']) & (distance <= radius * factors[:, None])
        # Keep the original normalization: a wider search must not make a distant
        # tentative track artificially cheaper than a nearby established track.
        cost = distance / radius + .25 * np.abs(np.log(left_size[:, None] / right_size[None])).sum(axis=2)
        return np.where(allowed, cost, 1.e6)

    def update(self, rows, frame_id, source, matrix, reliable):
        # Move every live track into this frame, including tracks missing a box.
        matrix = matrix if reliable else np.eye(3)
        for track in self.tracks.values():
            track['velocity'] = track['velocity'] @ matrix[:2, :2].T
            center, size = centers([track['prediction']])
            center = warp(center, matrix)[0] + track['velocity']
            size = size[0] * np.sqrt(abs(np.linalg.det(matrix[:2, :2])))
            track['prediction'] = dict(bbox_xyxy=np.r_[center-size/2, center+size/2].tolist())
        ids = list(self.tracks)
        costs = self._costs(ids, rows)
        a, b = linear_sum_assignment(costs)
        pairs = [(int(i), int(j)) for i, j in zip(a, b) if costs[i, j] < 1.e6]
        matched = {j: ids[i] for i, j in pairs}
        # Confidence is an engineering score; it does not alter assignments.
        evidence={}
        for a,b in pairs:
            alternatives=np.r_[np.delete(costs[a],b),np.delete(costs[:,b],a)]
            alternatives=alternatives[alternatives<1.e6]
            gap=max(0.,float(alternatives.min()-costs[a,b])) if len(alternatives) else 4.
            evidence[b]=dict(confidence=float(np.exp(-costs[a,b])*(1-np.exp(-min(gap,10.)))),
                cost=float(costs[a,b]),cost_gap=gap)
        result = []
        episode = next((p for p in Path(source).parts if p.startswith('episode_')), str(Path(source).parent))
        for j, row in enumerate(rows):
            identity = matched.get(j)
            if identity is None:
                identity = self.next_id
                self.next_id += 1
                track = dict(prediction=dict(row), velocity=np.zeros(2), hits=0, missed=0, last_frame=None)
                self.tracks[identity] = track
            else:
                actual, _ = centers([row])
                predicted, _ = centers([self.tracks[identity]['prediction']])
                track = self.tracks[identity]
                track['velocity'] += (actual[0] - predicted[0]) / (track['missed'] + 1)
            previous = track['last_frame']
            gap = track['missed']
            track.update(prediction=dict(row), hits=track['hits']+1, missed=0, last_frame=frame_id)
            result.append(dict(row, track_id=identity, track_label=f'UAV{identity:03d}',
                track_uid=f'{episode}/UAV{identity:03d}',
                track_status='confirmed' if track['hits'] >= 2 else 'tentative',
                association=dict(method='motion_size_hungarian', previous_frame_index=previous,
                    **evidence.get(j,dict(confidence=0.,cost=None,cost_gap=None)),
                    recovered=previous is not None and gap > 0, missed_frames=gap,
                    motion_reliable=bool(reliable))))
        live = {r['track_id'] for r in result}
        for identity in list(self.tracks):
            if identity not in live:
                self.tracks[identity]['missed'] += 1
                if self.tracks[identity]['missed'] > self.max_missed:
                    del self.tracks[identity]
        return result


def draw_tracks(rgb, rows):
    image = Image.fromarray(rgb)
    pen = ImageDraw.Draw(image)
    for row in rows:
        color = tuple(round(c*255) for c in colorsys.hsv_to_rgb((row['track_id']*.61803398875)%1, .7, 1))
        x0,y0,x1,y1 = row['bbox_xyxy']
        pen.rectangle((x0,y0,x1,y1), outline=color, width=2)
        label = f"{row['track_label']}: {row['detection_score']:.2f}"
        pen.text((max(0,x0),max(0,y0-13)),label,fill=color,stroke_width=1,stroke_fill=(0,0,0))
    return image
