#!/usr/bin/env python3
"""Create selected native Hugging Face 3D previews of LiDAR, COLMAP and boxes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ndf_dataset import NDFDataset
from ndf_dataset.geometry.transforms import transform_pointcloud
from ndf_dataset.io import load_bboxes_3d, load_pointcloud
from ndf_dataset.visualization.three_d import (
    load_colmap_cloud, sample_cloud, point_glyph_mesh, export_glb)


def choose_timestamps(scene, count):
    """Pick evenly spaced samples, preferring nonempty annotations near each target."""
    if count < 1:
        raise ValueError('Samples per scene must be positive')
    if not scene.timestamps:
        return []
    selected = set()
    for fraction in np.linspace(0, 1, min(count, len(scene)), endpoint=False) + .5 / min(count, len(scene)):
        target = scene.timestamps[min(int(fraction * len(scene)), len(scene) - 1)]
        candidates = sorted(scene.timestamps, key=lambda ts: (abs(ts - target), ts))
        fallback = next((ts for ts in candidates if ts not in selected), None)
        for timestamp in candidates:
            if timestamp not in selected and load_bboxes_3d(scene.bboxes_3d[timestamp]):
                selected.add(timestamp)
                break
        else:
            if fallback is not None:
                selected.add(fallback)
    return sorted(selected)


def export_previews(root, output, repo_id, samples_per_scene=1, max_map=60000,
                    max_lidar=30000, voxel_size=.05, map_frame='base_link', map_transform=None, lidar_margin=1.):
    dataset = NDFDataset(str(root))
    map_path = Path(root) / 'map/dense_cleaned.ply'
    map_points, map_colors = load_colmap_cloud(map_path)
    transform = (np.asarray(map_transform, dtype=float) if map_transform is not None
                 else dataset.get_transform(map_frame, 'base_link'))
    if transform is None or transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('A finite 4x4 COLMAP-to-base_link transform is required')
    if not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError('COLMAP transform must be homogeneous')
    map_points = transform_pointcloud(map_points, transform)
    map_points, map_colors = sample_cloud(map_points, map_colors, max_map, voxel_size)
    if not len(map_points):
        raise ValueError('COLMAP reconstruction has no finite points')
    if not np.isfinite(lidar_margin) or lidar_margin < 0:
        raise ValueError('LiDAR crop margin must be finite and nonnegative')
    crop_min = map_points.min(axis=0) - lidar_margin
    crop_max = map_points.max(axis=0) + lidar_margin
    map_mesh = point_glyph_mesh(map_points, map_colors)
    output = Path(output)
    rows = []
    for name, scene in dataset.scenes.items():
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError(f'Invalid scene name: {name!r}')
        for timestamp in choose_timestamps(scene, samples_per_scene):
            files = scene.get_sample_files(timestamp)
            boxes = load_bboxes_3d(files.bboxes_3d_path)
            if files.lidar is None:
                continue
            lidar_transform = dataset.get_transform(files.lidar.frame_id, 'base_link')
            if lidar_transform is None:
                raise ValueError(f'LiDAR-to-base_link calibration missing for {name}')
            points = transform_pointcloud(load_pointcloud(files.lidar.path), lidar_transform)
            raw_lidar_count = len(points)
            inside = np.isfinite(points).all(axis=1) & ((points >= crop_min) & (points <= crop_max)).all(axis=1)
            points = points[inside]
            if not len(points):
                raise ValueError(f'LiDAR and reconstruction bounds do not overlap for {name}; check alignment')
            colors = np.tile([65, 205, 245], (len(points), 1)).astype(np.uint8)
            points, colors = sample_cloud(points, colors, max_lidar, voxel_size)
            lidar_mesh = point_glyph_mesh(points, colors)
            folder = output / 'viewer/3d' / name / str(timestamp)
            folder.mkdir(parents=True, exist_ok=True)
            metadata = {'scene': name, 'timestamp_ns': str(timestamp),
                'lidar_timestamp_ns': str(files.lidar.timestamp), 'obj_ids': [box.obj_id for box in boxes],
                'lidar_points': len(points), 'colmap_points': len(map_points),
                'map_source': 'map/dense_cleaned.ply', 'map_frame': map_frame,
                'map_to_base_link': transform.tolist(), 'voxel_size_m': voxel_size,
                'point_glyph_radius_m': .012, 'bbox_edge_radius_m': .014,
                'raw_lidar_points': raw_lidar_count,
                'lidar_crop_base_link': [crop_min.tolist(), crop_max.tolist()],
                'lidar_crop_margin_m': lidar_margin}
            variants = {'lidar_boxes': {'LiDAR': lidar_mesh},
                        'colmap_boxes': {'COLMAP': map_mesh},
                        'overlay': {'LiDAR': lidar_mesh, 'COLMAP': map_mesh}}
            row = {'scene': name, 'timestamp_ns': str(timestamp), 'object_count': len(boxes),
                   'lidar_points': len(points), 'colmap_points': len(map_points)}
            for variant, layers in variants.items():
                path = folder / f'{variant}.glb'
                export_glb(path, layers, boxes, dict(metadata, view=variant))
                row[variant] = f'https://huggingface.co/datasets/{repo_id}/blob/main/{path.relative_to(output).as_posix()}'
            (folder / 'sample.json').write_text(json.dumps(metadata, indent=2) + '\n')
            rows.append(row)
            print(f'{name}: {timestamp}, {len(boxes)} boxes, {len(points)} LiDAR / {len(map_points)} map points', flush=True)
    if not rows:
        raise ValueError('No scene samples with LiDAR were available')
    pq.write_table(pa.Table.from_pylist(rows), output / 'viewer/3d/index.parquet')
    manifest = {'samples': rows, 'map_to_base_link': transform.tolist(), 'source_frame': 'base_link', 'voxel_size_m': voxel_size, 'lidar_crop_margin_m': lidar_margin}
    (output / 'viewer/3d/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def update_3d_card(original, manifest):
    """Add 3D sample links and a metadata subset without replacing existing viewers."""
    lines = original.splitlines(keepends=True)
    if not lines or lines[0].strip() != '---':
        metadata, body = {}, original
    else:
        stop = next(i for i in range(1, len(lines)) if lines[i].strip() == '---')
        metadata = yaml.safe_load(''.join(lines[1:stop])) or {}
        body = ''.join(lines[stop + 1:])
    configs = [config for config in metadata.get('configs', []) if config['config_name'] != '3d-samples']
    configs.append({'config_name': '3d-samples', 'data_files': [
        {'split': 'preview', 'path': 'viewer/3d/index.parquet'}]})
    metadata['configs'] = configs
    begin, end = '<!-- ndf-viewer-3d:start -->', '<!-- ndf-viewer-3d:end -->'
    if begin in body:
        start = body.index(begin)
        stop = body.index(end, start) + len(end)
        body = body[:start] + body[stop:]
    section = f'''{begin}
## Interactive 3D samples

Open a link below to rotate, pan, zoom, or enter full screen in Hugging Face's
native GLB viewer. The `3d-samples` dataset subset also lists these links.

- **LiDAR + boxes**: cyan scan points and colored 3D annotation boxes.
- **COLMAP + boxes**: the colored reconstruction from `map/dense_cleaned.ply`
  with the same sample's boxes.
- **Overlay**: both point clouds with those boxes in a common coordinate frame.

Clouds are reduced with a {manifest.get('voxel_size_m', .05) * 100:g} cm voxel grid and point-count caps for browser
performance. Small 12 mm point glyphs and 14 mm box edges make them visible in
standard mesh viewers. Preview LiDAR is cropped to the map bounds plus a
{manifest.get('lidar_crop_margin_m', 1.):g} metre margin to keep the bus interior visible.
The original geometry is retained in the source files.
All layers are aligned in base_link (metres), with a shared display rotation
from Z-up to glTF Y-up. This release's map is treated as base_link-aligned;
a different reconstruction needs its own alignment transform. The map is
static, while the LiDAR and boxes belong to the listed sample. Object IDs and
attributes are stored on box meshes; `sample.json` records timestamps and transforms.

| Scene / sample timestamp (ns) | LiDAR + boxes | COLMAP + boxes | Overlay |
| --- | --- | --- | --- |
'''
    for row in manifest['samples']:
        section += (f"| {row['scene']} / {row['timestamp_ns']} | [Open 3D]({row['lidar_boxes']}) | "
                    f"[Open 3D]({row['colmap_boxes']}) | [Open 3D]({row['overlay']}) |\n")
    section += end + '\n'
    return '---\n' + yaml.safe_dump(metadata, sort_keys=False) + '---\n' + body.rstrip() + '\n\n' + section


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repo-id', default='evgenygorelik96/multiview_incabin_dataset')
    parser.add_argument('--samples-per-scene', type=int, default=1)
    parser.add_argument('--max-map-points', type=int, default=60000)
    parser.add_argument('--max-lidar-points', type=int, default=30000)
    parser.add_argument('--voxel-size', type=float, default=.05)
    parser.add_argument('--map-frame', default='base_link')
    parser.add_argument('--lidar-margin', type=float, default=1.)
    parser.add_argument('--map-transform', type=Path, help='JSON 4x4 map-to-base_link matrix')
    parser.add_argument('--dataset-card', type=Path)
    args = parser.parse_args()
    matrix = json.loads(args.map_transform.read_text()) if args.map_transform else None
    manifest = export_previews(args.root, args.output, args.repo_id, args.samples_per_scene,
        args.max_map_points, args.max_lidar_points, args.voxel_size, args.map_frame, matrix, args.lidar_margin)
    if args.dataset_card:
        (args.output / 'README.md').write_text(update_3d_card(args.dataset_card.read_text(), manifest))
