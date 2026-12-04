#!/usr/bin/env python3
"""Export every annotated sample into image-enabled Hugging Face Parquet files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import yaml

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Features, Image, Value
from tqdm import tqdm

# Also support running directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ndf_dataset import NDFDataset
from ndf_dataset.io import load_bboxes_3d, load_pointcloud
from ndf_dataset.visualization.previews import camera_mosaic, lidar_bev


def viewer_features():
    return Features({
        'scene': Value('string'),
        'timestamp_ns': Value('string'),
        'rgb_boxes': Image(), 'depth': Image(), 'lidar_bev': Image(),
        'object_count': Value('int32'),
        'objects': [{
            'obj_id': Value('string'), 'label': Value('string'),
            'attribute': Value('string'), 'action': Value('string'),
            'center': [Value('float64')], 'size': [Value('float64')],
            'rotation_xyzw': [Value('float64')], 'velocity': [Value('float64')],
            'corners': [[Value('float64')]],
        }],
        'cameras': [{'name': Value('string'), 'type': Value('string'),
                     'timestamp_ns': Value('string'), 'file': Value('string')}],
        'lidar_timestamp_ns': Value('string'), 'lidar_file': Value('string'),
        'boxes_file': Value('string'),
    })


def repository_path(path, root, scene):
    if path is None:
        return None
    relative = Path(path).relative_to(root)
    # Flat local exports are published with scene directories on the Hub.
    expected = 5 if relative.parts[0] == 'cameras' else 2
    if scene is not None and len(relative.parts) == expected:
        relative = relative.parent / scene / relative.name
    return relative.as_posix()


def build_row(dataset, timestamp, depth_scale=.001):
    files = dataset.get_sample_files(timestamp)
    boxes = load_bboxes_3d(files.bboxes_3d_path)
    points = load_pointcloud(files.lidar.path) if files.lidar else None
    transform = dataset.get_transform(dataset.lidar_frame, 'base_link') if files.lidar else None
    # Without calibration retain sensor images, but avoid a misleading BEV box overlay.
    bev_boxes = boxes if transform is not None else []
    row = {
        'scene': files.scene_id or 'unassigned', 'timestamp_ns': str(files.timestamp),
        'rgb_boxes': camera_mosaic(files.cameras.get('color', {}), boxes, dataset.calibration),
        'depth': camera_mosaic(files.cameras.get('depth', {}), boxes, dataset.calibration,
                               depth=True, depth_scale=depth_scale),
        'lidar_bev': lidar_bev(points, bev_boxes, transform),
        'object_count': len(boxes),
        'objects': [{
            'obj_id': str(box.obj_id) if box.obj_id is not None else None,
            'label': box.bbox_label, 'attribute': box.attr, 'action': box.action,
            'center': box.bbox_center.tolist(), 'size': box.bbox_size.tolist(),
            'rotation_xyzw': box.bbox_rotation.tolist(),
            'velocity': box.velocity.tolist() if box.velocity is not None else None,
            'corners': box.bbox_corners.tolist(),
        } for box in boxes],
        'cameras': [{'name': name, 'type': kind,
                     'timestamp_ns': str(frame.timestamp) if frame.timestamp is not None else None,
                     'file': repository_path(frame.path, dataset.root, files.scene_id)}
                    for kind, cameras in files.cameras.items() for name, frame in cameras.items()],
        'lidar_timestamp_ns': str(files.lidar.timestamp) if files.lidar else None,
        'lidar_file': repository_path(files.lidar.path, dataset.root, files.scene_id) if files.lidar else None,
        'boxes_file': repository_path(files.bboxes_3d_path, dataset.root, files.scene_id),
    }
    return row


def viewer_configs(scenes):
    configs = [{'config_name': 'samples', 'default': True, 'data_files': [
        {'split': 'preview', 'path': 'viewer/data/*/*.parquet'}]}]
    for name in scenes:
        configs.append({'config_name': 'scene--' + name, 'data_files': [
            {'split': 'preview', 'path': f'viewer/data/{name}/*.parquet'}]})
    return configs


def update_dataset_card(original, manifest):
    """Preserve the dataset card and configure image-enabled preview subsets."""
    metadata = {}
    body = original
    lines = original.splitlines(keepends=True)
    if lines and lines[0].strip() == '---':
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == '---'), None)
        if end is None:
            raise ValueError('Dataset card front matter is not closed')
        metadata = yaml.safe_load(''.join(lines[1:end])) or {}
        body = ''.join(lines[end + 1:])
    other_configs = [config for config in metadata.get('configs', [])
                     if config['config_name'] != 'samples'
                     and not config['config_name'].startswith('scene--')]
    metadata['configs'] = viewer_configs(manifest['scenes']) + other_configs
    begin, end = '<!-- ndf-viewer:start -->', '<!-- ndf-viewer:end -->'
    if begin in body:
        start = body.index(begin)
        stop = body.index(end, start) + len(end)
        body = body[:start] + body[stop:]
    section = f"""{begin}
## Interactive dataset viewer

The **samples** subset contains all {manifest['rows']:,} annotated samples.
Select a **scene--...** subset to browse one recording. The **preview** split is a
browsing collection, not a prescribed training or evaluation split.

- **rgb_boxes**: camera mosaics with projected 3D boxes, object IDs and attributes.
- **depth**: camera mosaics colorized from 0 m (blue) to 10 m (red); black is invalid.
  Stored depth is converted to metres with a factor of {manifest['depth_scale']}.
- **lidar_bev**: top-down XY point cloud preview with boxes in base_link when
  calibration is available; x points up, y left, and the range is +/-12 m.
- **objects**: 3D box geometry, obj_id, attribute, action and velocity.
- **cameras**, **lidar_file**, **boxes_file**: paths to the full-resolution data.

These are reduced-size browsing previews. Original images, scans and annotations
are available in the cameras/, lidar/ and bboxes_3d/ scene subfolders. Sensor
frames use nearest timestamps within each scene and can be asynchronous.
Nanosecond timestamps are strings to preserve their exact integer precision.
{end}
"""
    return '---\n' + yaml.safe_dump(metadata, sort_keys=False) + '---\n' + body.rstrip() + '\n\n' + section


def export_viewer(root, output, workers=4, shard_rows=256, limit=None, depth_scale=.001):
    dataset = NDFDataset(str(root))
    output = Path(output)
    features = viewer_features()
    timelines = {name: scene.timestamps for name, scene in dataset.scenes.items()}
    unassigned = [ts for ts in dataset.timestamps if ts not in dataset.scene_by_timestamp]
    if unassigned:
        timelines['unassigned'] = unassigned
    exported = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, timestamps in timelines.items():
            if limit is not None:
                timestamps = timestamps[:limit]
            if not timestamps:
                continue
            # Names are directory components, never paths supplied by metadata.
            if Path(name).name != name or name in ('.', '..'):
                raise ValueError(f'Invalid scene name: {name!r}')
            folder = output / 'viewer/data' / name
            folder.mkdir(parents=True, exist_ok=True)
            for start in tqdm(range(0, len(timestamps), shard_rows), desc=name):
                batch = timestamps[start:start + shard_rows]
                rows = list(pool.map(lambda ts: build_row(dataset, ts, depth_scale), batch))
                table = pa.Table.from_pylist(rows, schema=features.arrow_schema)
                pq.write_table(table, folder / f'part-{start // shard_rows:05d}.parquet',
                               compression='zstd', row_group_size=32)
            exported[name] = len(timestamps)
    manifest = {'scenes': exported, 'rows': sum(exported.values()), 'depth_scale': depth_scale}
    (output / 'viewer').mkdir(parents=True, exist_ok=True)
    (output / 'viewer/configs.yaml').write_text(yaml.safe_dump({'configs': viewer_configs(exported)}, sort_keys=False))
    (output / 'viewer/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--shard-rows', type=int, default=256)
    parser.add_argument('--limit-per-scene', type=int)
    parser.add_argument('--depth-scale', type=float, default=.001)
    parser.add_argument('--dataset-card', type=Path, help='Existing dataset card to preserve and update in the output')
    args = parser.parse_args()
    if args.workers < 1 or args.shard_rows < 1 or (args.limit_per_scene is not None and args.limit_per_scene < 1):
        parser.error('Worker, shard and limit counts must be positive')
    manifest = export_viewer(args.root, args.output, args.workers, args.shard_rows,
                             args.limit_per_scene, args.depth_scale)
    if args.dataset_card is not None:
        (args.output / 'README.md').write_text(update_dataset_card(args.dataset_card.read_text(), manifest))
    print(manifest)
