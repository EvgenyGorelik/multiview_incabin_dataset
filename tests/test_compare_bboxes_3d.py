"""Geometry and detection matching regression checks."""
import argparse
import json
import tempfile
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

spec = importlib.util.spec_from_file_location(
    'compare_bboxes_3d', Path(__file__).resolve().parents[1] / 'scripts/evaluation/compare_bboxes_3d.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def box(center=(0, 0, 0), quat=(0, 0, 0, 1), label='human'):
    return comparison.Box(dict(bbox_label=label, bbox_center=center,
                               bbox_size=[2, 2, 2], bbox_rotation=quat))


class ComparisonTests(unittest.TestCase):
    def test_intersection(self):
        self.assertAlmostEqual(comparison.iou_3d(box(), box()), 1)
        self.assertAlmostEqual(comparison.iou_3d(box(), box((1, 0, 0))), 1 / 3)
        self.assertEqual(comparison.iou_3d(box(), box((2, 0, 0))), 0)
        self.assertAlmostEqual(comparison.iou_3d(
            box(), box(quat=Rotation.from_euler('z', 45, degrees=True).as_quat())), 1 / np.sqrt(2))

    def test_arbitrary_common_rotation_preserves_iou(self):
        r = Rotation.from_euler('xyz', [23, 47, 83], degrees=True)
        self.assertAlmostEqual(comparison.iou_3d(
            box(quat=r.as_quat()), box(r.apply([1, 0, 0]), r.as_quat())), 1 / 3)

    def test_class_and_one_to_one_matching(self):
        self.assertEqual(len(comparison.match_boxes([box(), box()], [box()], .5)), 1)
        self.assertEqual(comparison.match_boxes([box(label='other')], [box()], .5), [])
        self.assertEqual(comparison.match_boxes([], [box()], .5), [])

    def test_matching_prioritizes_valid_match_count(self):
        values = iter([.99, .5, .5, .49])
        with patch.object(comparison, 'iou_3d', side_effect=lambda *_: next(values)):
            matches = comparison.match_boxes([box(), box()], [box(), box()], .5)
        self.assertEqual({(i, j) for i, j, _ in matches}, {(0, 1), (1, 0)})

    def test_missing_frames_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pred, gt, output = root / 'pred', root / 'gt', root / 'output'
            for folder in (pred, gt, output):
                folder.mkdir()
            data = dict(bbox_center=[0, 0, 0], bbox_size=[2, 2, 2],
                        bbox_rotation=[0, 0, 0, 1])
            (pred / '1.json').write_text(json.dumps([data]))
            (gt / '2.json').write_text(json.dumps([dict(data, bbox_label='human')]))
            args = argparse.Namespace(predictions=pred, ground_truth=gt, output=output,
                                      iou_threshold=.5, frames='union', default_label='unknown')
            with patch('builtins.print'):
                comparison.compare(args)
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['evaluated_frames'], 2)
            self.assertEqual(summary['overall']['fp'], 1)
            self.assertEqual(summary['overall']['fn'], 1)
            self.assertEqual(summary['boxes_missing_label']['predictions'], 1)
            self.assertEqual(comparison.load_boxes(pred / '1.json', 'human')[0].label, 'human')

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            box(quat=[0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
