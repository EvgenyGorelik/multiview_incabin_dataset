#!/usr/bin/env python3
"""Compare timestamp-named NDF boxes in a shared coordinate system.

Requires numpy and scipy. Matches same-class boxes independently per frame,
maximizing match count first and total rotated 3D IoU second. Object/pose IDs
and auxiliary metadata are ignored. This is thresholded detection evaluation,
not average precision (AP), and does not evaluate tracking.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


TRIPLES = np.array(list(itertools.combinations(range(12), 3)))


class Box:
    def __init__(self, data, default_label='unknown'):
        self.missing_label = 'bbox_label' not in data
        self.label = data.get('bbox_label', default_label)
        self.center = np.asarray(data['bbox_center'], dtype=float)
        self.size = np.asarray(data['bbox_size'], dtype=float)
        quat = np.asarray(data['bbox_rotation'], dtype=float)
        if (not isinstance(self.label, str) or self.center.shape != (3,)
                or self.size.shape != (3,) or quat.shape != (4,)
                or not all(np.isfinite(v).all() for v in (self.center, self.size, quat))
                or np.any(self.size <= 0) or np.linalg.norm(quat) == 0):
            raise ValueError('invalid label, center, size, or xyzw quaternion')
        self.rotation = Rotation.from_quat(quat)
        axes = self.rotation.as_matrix().T
        self.normals = np.concatenate((axes, -axes))
        self.offsets = np.tile(self.size / 2, 2)
        self.volume = float(np.prod(self.size))
        extent = np.abs(axes.T) @ (self.size / 2)
        self.low, self.high = self.center - extent, self.center + extent


def iou_3d(a, b):
    """Exact convex intersection of two arbitrarily oriented cuboids."""
    if np.any(np.minimum(a.high, b.high) <= np.maximum(a.low, b.low)):
        return 0.0
    # Translate to the first center to avoid cancellation at large coordinates.
    normals = np.concatenate((a.normals, b.normals))
    offsets = np.concatenate((a.offsets, b.offsets + b.normals @ (b.center - a.center)))
    matrices = normals[TRIPLES]
    valid = np.abs(np.linalg.det(matrices)) > 1e-10
    if not valid.any():
        return 0.0
    vertices = np.linalg.solve(matrices[valid], offsets[TRIPLES[valid]][..., None])[..., 0]
    vertices = vertices[np.all(vertices @ normals.T <= offsets + 1e-9, axis=1)]
    vertices = np.unique(np.round(vertices, decimals=10), axis=0)
    if len(vertices) < 4:
        return 0.0
    try:
        intersection = min(ConvexHull(vertices).volume, a.volume, b.volume)
    except QhullError:
        return 0.0
    return float(np.clip(intersection / (a.volume + b.volume - intersection), 0, 1))


def load_boxes(path, default_label='unknown'):
    if path is None:
        return []
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, list):
            raise ValueError('expected a JSON list')
        return [Box(item, default_label) for item in data]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError('{}: {}'.format(path, exc)) from exc


def match_boxes(predictions, truth, threshold):
    if not predictions or not truth:
        return []
    overlaps = np.zeros((len(predictions), len(truth)))
    for i, pred in enumerate(predictions):
        for j, gt in enumerate(truth):
            if pred.label == gt.label:
                overlaps[i, j] = iou_3d(pred, gt)
    eligible = overlaps >= threshold
    # A bonus larger than the maximum possible total IoU prioritizes TP count.
    scores = eligible * (min(overlaps.shape) + 1 + overlaps)
    rows, cols = linear_sum_assignment(-scores)
    return [(int(i), int(j), float(overlaps[i, j]))
            for i, j in zip(rows, cols) if eligible[i, j]]


def metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def compare(args):
    pred_files = {p.name: p for p in args.predictions.glob('*.json')}
    gt_files = {p.name: p for p in args.ground_truth.glob('*.json')}
    if not pred_files or not gt_files:
        raise ValueError('both input directories must contain JSON files')
    names = sorted(set(pred_files) | set(gt_files))
    if args.frames == 'common':
        names = sorted(set(pred_files) & set(gt_files))
    if not names:
        raise ValueError('no frames to compare')
    counts, errors = {}, []
    missing_labels = dict(predictions=0, ground_truth=0)
    with (args.output / 'frames.csv').open('w', newline='') as frame_file, (args.output / 'matches.csv').open('w', newline='') as match_file:
        frames = csv.writer(frame_file)
        matches = csv.writer(match_file)
        frames.writerow(['frame', 'prediction_file_present', 'ground_truth_file_present', 'predictions', 'ground_truth', 'tp', 'fp', 'fn'])
        matches.writerow(['frame', 'label', 'prediction_index', 'ground_truth_index', 'iou_3d', 'center_error_m', 'size_error_m', 'rotation_error_deg'])
        for number, name in enumerate(names, 1):
            pred = load_boxes(pred_files.get(name), args.default_label)
            gt = load_boxes(gt_files.get(name), args.default_label)
            missing_labels['predictions'] += sum(b.missing_label for b in pred)
            missing_labels['ground_truth'] += sum(b.missing_label for b in gt)
            pairs = match_boxes(pred, gt, args.iou_threshold)
            for label in {b.label for b in pred + gt}:
                tp = sum(pred[i].label == label for i, _, _ in pairs)
                c = counts.setdefault(label, [0, 0, 0])
                c[0] += tp
                c[1] += sum(b.label == label for b in pred) - tp
                c[2] += sum(b.label == label for b in gt) - tp
            for i, j, overlap in pairs:
                a, b = pred[i], gt[j]
                error = [overlap, float(np.linalg.norm(a.center - b.center)),
                         float(np.linalg.norm(a.size - b.size)),
                         float(np.degrees((a.rotation.inv() * b.rotation).magnitude()))]
                errors.append(error)
                matches.writerow([name, a.label, i, j] + error)
            frames.writerow([name, name in pred_files, name in gt_files, len(pred), len(gt), len(pairs), len(pred) - len(pairs), len(gt) - len(pairs)])
            if number % 1000 == 0:
                print('Compared {}/{} frames'.format(number, len(names)), flush=True)
    totals = np.sum(list(counts.values()), axis=0).tolist() if counts else [0, 0, 0]
    summary = dict(predictions=str(args.predictions.resolve()), ground_truth=str(args.ground_truth.resolve()),
                   iou_threshold=args.iou_threshold, frame_policy=args.frames,
                   default_label=args.default_label, boxes_missing_label=missing_labels,
                   evaluated_frames=len(names), common_frames=len(set(pred_files) & set(gt_files)),
                   prediction_only_frames=len(set(pred_files) - set(gt_files)),
                   ground_truth_only_frames=len(set(gt_files) - set(pred_files)),
                   overall=metrics(*totals), per_class={k: metrics(*v) for k, v in sorted(counts.items())})
    summary['matched_box_means'] = dict(zip(
        ['iou_3d', 'center_error_m', 'size_error_m', 'rotation_error_deg'],
        np.mean(errors, axis=0).tolist() if errors else [None] * 4))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--ground-truth', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('bbox_comparison'))
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    parser.add_argument('--default-label', default='unknown',
                        help='class for boxes without bbox_label (default: unknown)')
    parser.add_argument('--frames', choices=['union', 'common'], default='union',
                        help='union counts missing files as empty; common evaluates shared filenames only')
    args = parser.parse_args()
    if not 0 < args.iou_threshold <= 1:
        parser.error('--iou-threshold must be in (0, 1]')
    if not args.predictions.is_dir() or not args.ground_truth.is_dir():
        parser.error('input directories must exist')
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        compare(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, 'Error: {}\n'.format(exc))


if __name__ == '__main__':
    main()
