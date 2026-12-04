"""Hugging Face preview export integrity and image feature serialization."""

import importlib.util
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

HAS_VIEWER = all(importlib.util.find_spec(name) for name in ('datasets', 'pyarrow'))


@unittest.skipUnless(HAS_VIEWER, 'Install the viewer optional dependencies')
class ViewerExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'scripts/converters/export_hf_viewer.py'
        spec = importlib.util.spec_from_file_location('export_hf_viewer', path)
        cls.exporter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.exporter)

    def test_parquet_retains_images_annotations_and_exact_timestamps(self):
        import pyarrow.parquet as pq
        from datasets import Dataset, Image as ImageFeature, load_dataset

        with TemporaryDirectory() as folder:
            root = Path(folder) / 'source'
            output = Path(folder) / 'export'
            timestamp = 1779354652243814114
            camera = root / 'cameras/color/front_color'
            (camera / 'images').mkdir(parents=True)
            (camera / 'camera_info.yaml').write_text(
                'image_width: 32\nimage_height: 32\ncamera_matrix:\n'
                '  data: [16, 0, 16, 0, 16, 16, 0, 0, 1]\n')
            Image.new('RGB', (32, 32), 'white').save(camera / 'images' / f'{timestamp}.png')
            (root / 'bboxes_3d').mkdir()
            (root / 'bboxes_3d' / f'{timestamp}.json').write_text(json.dumps([dict(
                bbox_label='human', obj_id=7, pose_id='ignored', attr='standing', action='none',
                bbox_center=[0, 0, 2], bbox_size=[1, 1, 1], bbox_rotation=[0, 0, 0, 1],
                bbox_corners=[[x, y, z] for z in (1.5, 2.5) for x, y in
                              ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])]))
            (root / 'scenes.json').write_text(json.dumps({'scene-1': {
                'cameras': {'front_color': [str(camera / 'images' / f'{timestamp}.png')]}}}))
            (root / 'lidar').mkdir()
            np.array([[0, 0, 1, 0], [1, 2, 3, 0]], dtype=np.float32).tofile(
                root / 'lidar' / f'{timestamp}.bin')
            result = self.exporter.export_viewer(root, output, workers=1, shard_rows=1)
            self.assertEqual(result['rows'], 1)
            path = next(output.rglob('*.parquet'))
            table = pq.read_table(path)
            row = table.to_pylist()[0]
            self.assertEqual(row['timestamp_ns'], str(timestamp))
            self.assertEqual(row['objects'][0]['obj_id'], '7')
            self.assertEqual(row['objects'][0]['attribute'], 'standing')
            self.assertIsNone(row['objects'][0]['velocity'])
            self.assertTrue(row['cameras'][0]['file'].endswith(f'/scene-1/{timestamp}.png'))
            self.assertIsNone(row['depth'])
            self.assertEqual(Image.open(BytesIO(row['rgb_boxes']['bytes'])).size, (320, 204))
            features = self.exporter.viewer_features().from_arrow_schema(table.schema)
            self.assertIsInstance(features['rgb_boxes'], ImageFeature)
            dataset = Dataset.from_parquet(str(path), cache_dir=str(Path(folder) / 'cache'))
            self.assertEqual(dataset[0]['rgb_boxes'].size, (320, 204))
            config = self.exporter.viewer_configs({'scene-1': 1})[0]
            split = config['data_files'][0]['split']
            configured = load_dataset('parquet', data_files={split: str(path)}, split=split,
                                      cache_dir=str(Path(folder) / 'configured-cache'))
            self.assertEqual(configured[0]['scene'], 'scene-1')

    def test_card_preserves_metadata_and_replaces_viewer_section(self):
        import yaml
        manifest = {'rows': 42, 'scenes': {'bus': 42}, 'depth_scale': .001}
        original = '---\nlicense: mit\nconfigs:\n- config_name: 3d-samples\n  data_files: viewer/3d/index.parquet\n---\n# Original title\nDescription.\n'
        card = self.exporter.update_dataset_card(original, manifest)
        metadata = yaml.safe_load(card.split('---')[1])
        self.assertEqual(metadata['license'], 'mit')
        self.assertEqual(metadata['configs'][-1]['config_name'], '3d-samples')
        self.assertEqual(metadata['configs'][0]['config_name'], 'samples')
        self.assertEqual(metadata['configs'][1]['config_name'], 'scene--bus')
        self.assertIn('# Original title', card)
        self.assertEqual(self.exporter.update_dataset_card(card, manifest).count('## Interactive dataset viewer'), 1)

    def test_empty_export_has_a_manifest(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / 'source'
            root.mkdir()
            output = Path(folder) / 'export'
            self.assertEqual(self.exporter.export_viewer(root, output)['rows'], 0)
            self.assertTrue((output / 'viewer/manifest.json').is_file())


if __name__ == '__main__':
    unittest.main()
