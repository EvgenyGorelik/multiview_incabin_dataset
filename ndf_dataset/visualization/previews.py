"""Compact RGB, depth and LiDAR previews for the Hugging Face viewer."""

from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw

from ndf_dataset.geometry.transforms import transform_pointcloud

EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
         (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
COLORS = ('#ffca3a', '#8ac926', '#ff595e', '#46ccff', '#e091ff')


def jpeg_bytes(image):
    buffer = BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=80)
    return {'bytes': buffer.getvalue(), 'path': None}


def camera_mosaic(frames, boxes, calibration, depth=False, width=320, depth_scale=.001):
    """Label camera views and overlay boxes or colorize depth (0–10 metres)."""
    if not frames:
        return None
    tile_height = 204
    columns = min(2, len(frames))
    canvas = Image.new('RGB', (columns * width, math.ceil(len(frames) / columns) * tile_height), '#101820')
    for number, (name, frame) in enumerate(sorted(frames.items())):
        tile = Image.new('RGB', (width, tile_height), '#101820')
        draw = ImageDraw.Draw(tile)
        draw.text((6, 5), name + (' | 0-10 m' if depth else ''), fill='white')
        if frame.path is not None:
            with Image.open(frame.path) as source:
                if depth:
                    values = np.asarray(source.convert('I'), dtype=float) * depth_scale
                    valid = np.isfinite(values) & (values > 0)
                    fraction = np.clip(np.nan_to_num(values) / 10, 0, 1)
                    rgb = np.stack((fraction, 1 - np.abs(2 * fraction - 1), 1 - fraction), axis=-1)
                    rgb[~valid] = 0
                    view = Image.fromarray((rgb * 255).astype(np.uint8))
                else:
                    view = source.convert('RGB')
                original_size = view.size
                view.thumbnail((width, tile_height - 24))
                tile.paste(view, (0, 24))
            transform = calibration.get_transform('base_link', frame.camera.frame_id)
            if not depth and transform is not None:
                for index, box in enumerate(boxes):
                    points = transform_pointcloud(box.bbox_corners, transform)
                    projected = points @ frame.camera.intrinsics.T
                    in_front = np.isfinite(projected).all(axis=1) & (points[:, 2] > .05)
                    uv = projected[:, :2] / np.where(in_front, projected[:, 2], 1)[:, None]
                    uv *= np.array(view.size) / np.array(original_size)
                    uv[:, 1] += 24
                    color = COLORS[index % len(COLORS)]
                    for start, end in EDGES:
                        if in_front[start] and in_front[end]:
                            draw.line([tuple(uv[start]), tuple(uv[end])], fill=color, width=2)
                    visible = uv[in_front]
                    if len(visible):
                        x, y = visible.mean(axis=0)
                        if 0 <= x < width and 24 <= y < tile_height:
                            label = f'{box.obj_id}: {box.attr or box.bbox_label}'
                            draw.text((x, y), label[:45], fill=color, stroke_width=1, stroke_fill='black')
        canvas.paste(tile, ((number % columns) * width, (number // columns) * tile_height))
    return jpeg_bytes(canvas)


def lidar_bev(points, boxes, transform=None, size=448, extent=12):
    """Top-down base-frame XY view, with x upward and y to the left."""
    if points is None:
        return None
    points = points[::max(1, len(points) // 50000)]
    if transform is not None:
        points = transform_pointcloud(points, transform)
    points = points[np.isfinite(points).all(axis=1)]
    valid = (np.abs(points[:, 0]) < extent) & (np.abs(points[:, 1]) < extent)
    points = points[valid]
    raster = np.full((size, size, 3), (16, 24, 32), dtype=np.uint8)
    def pixels(xyz):
        return np.stack(((extent - xyz[:, 1]) * (size - 1) / (2 * extent),
                         (extent - xyz[:, 0]) * (size - 1) / (2 * extent)), axis=-1)
    uv = pixels(points).astype(int)
    raster[uv[:, 1], uv[:, 0]] = (100, 200, 220)
    image = Image.fromarray(raster)
    draw = ImageDraw.Draw(image)
    draw.line((size // 2, 0, size // 2, size), fill='#334455')
    draw.line((0, size // 2, size, size // 2), fill='#334455')
    for index, box in enumerate(boxes):
        corners = pixels(box.bbox_corners[:4])
        color = COLORS[index % len(COLORS)]
        draw.line([tuple(p) for p in corners] + [tuple(corners[0])], fill=color, width=2)
        center = pixels(box.bbox_center[None])[0]
        draw.text(tuple(center), str(box.obj_id), fill=color)
    draw.text((8, 8), f'LiDAR XY | +/-{extent} m | x up, y left', fill='white')
    return jpeg_bytes(image)
