"""Coordinate, color and file-integrity checks for native GLB previews."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

HAS_3D = all(importlib.util.find_spec(name) for name in ('trimesh', 'datasets', 'pyarrow'))


@unittest.skipUnless(HAS_3D, 'Install the viewer optional dependencies')
class ThreeDPreviewTests(unittest.TestCase):
    def test_sampling_retains_colors_and_ignores_nonfinite_points(self):
        from ndf_dataset.visualization.three_d import sample_cloud
        points = np.array([[0, 0, 0], [.01, 0, 0], [1, 0, 0], [np.nan, 0, 0], [2, 0, 0]])
        colors = np.array([[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0]])
        sampled, rgb = sample_cloud(points, colors, maximum=2, voxel_size=.1)
        np.testing.assert_array_equal(sampled, [[0, 0, 0], [2, 0, 0]])
        np.testing.assert_array_equal(rgb[:, 0], [10, 50])
        with self.assertRaises(ValueError):
            sample_cloud(points, colors, maximum=0)

    def test_glb_contains_meshes_boxes_colors_and_shared_up_axis(self):
        import json
        import struct
        import trimesh
        from ndf_dataset.models import BoundingBox3D
        from ndf_dataset.visualization.three_d import export_glb, point_glyph_mesh
        center = np.array([10., 20., 30.])
        corners = center + np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                                     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
        box = BoundingBox3D('human', center, np.array([2., 2., 2.]), np.array([0, 0, 0, 1]),
                            corners, obj_id=7, attr='standing')
        points = np.array([[1., 2., 3.]])
        mesh = point_glyph_mesh(points, np.array([[10, 20, 30]], dtype=np.uint8))
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.glb'
            export_glb(path, {'LiDAR': mesh}, [box], {'timestamp_ns': '1779354652243814114'})
            data = path.read_bytes()
            magic, version, length = struct.unpack_from('<III', data)
            self.assertEqual((magic, version, length), (0x46546c67, 2, len(data)))
            json_length, chunk_type = struct.unpack_from('<II', data, 12)
            tree = json.loads(data[20:20 + json_length])
            self.assertEqual(chunk_type, 0x4e4f534a)
            self.assertIn('KHR_materials_unlit', tree['extensionsUsed'])
            for entry in tree['meshes']:
                for primitive in entry['primitives']:
                    self.assertEqual(primitive.get('mode', 4), 4)
                    self.assertIn('COLOR_0', primitive['attributes'])
            loaded = trimesh.load_scene(path, process=False)
            for name, expected in [('LiDAR', [1, 3, -2]), ('bbox_obj_7_0', [10, 30, -20])]:
                transform, geometry = loaded.graph[name]
                vertices = loaded.geometry[geometry].vertices
                actual = transform @ np.r_[vertices.mean(axis=0), 1]
                np.testing.assert_allclose(actual[:3], expected, atol=1e-5)
            box_mesh = next(geometry for name, geometry in loaded.geometry.items() if 'bbox_obj_7' in name)
            self.assertEqual(box_mesh.metadata['obj_id'], 7)
            self.assertEqual(box_mesh.metadata['attribute'], 'standing')

    def test_card_keeps_existing_configs_and_adds_3d_links_once(self):
        import yaml
        path = Path(__file__).resolve().parents[1] / 'scripts/converters/export_hf_3d.py'
        spec = importlib.util.spec_from_file_location('export_hf_3d', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = '---\nlicense: mit\nconfigs:\n- config_name: samples\n  default: true\n---\nExisting card.\n'
        row = {'scene': 'bus', 'timestamp_ns': '100', 'lidar_boxes': 'https://example.org/lidar.glb',
               'colmap_boxes': 'https://example.org/map.glb', 'overlay': 'https://example.org/all.glb'}
        card = module.update_3d_card(original, {'samples': [row]})
        metadata = yaml.safe_load(card.split('---')[1])
        self.assertEqual(metadata['license'], 'mit')
        self.assertEqual([config['config_name'] for config in metadata['configs']], ['samples', '3d-samples'])
        self.assertIn('Existing card.', card)
        self.assertEqual(module.update_3d_card(card, {'samples': [row]}).count('## Interactive 3D samples'), 1)


if __name__ == '__main__':
    unittest.main()
