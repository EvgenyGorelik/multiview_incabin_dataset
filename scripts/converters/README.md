## ROSBag Converter

Converts a ros bag to `NDFDataset` format.


<details>

<summary>Example of rosbag info</summary>

```
Files:             rosbag2_2026_05_21-09_40_56_0.mcap
Bag size:          17.9 GiB
Storage id:        mcap
ROS Distro:        jazzy
Duration:          127.724184844s
Start:             May 21 2026 09:40:56.835070054 (1779356456.835070054)
End:               May 21 2026 09:43:04.559254898 (1779356584.559254898)
Messages:          29610
Topic information: Topic: /edge_0/camera/color/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 1905 | Serialization Format: cdr
                   Topic: /edge_0/camera/color/image_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1572 | Serialization Format: cdr
                   Topic: /edge_0/camera/depth/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 2083 | Serialization Format: cdr
                   Topic: /edge_0/camera/depth/image_rect_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1788 | Serialization Format: cdr
                   Topic: /edge_1/camera/color/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 1911 | Serialization Format: cdr
                   Topic: /edge_1/camera/color/image_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1631 | Serialization Format: cdr
                   Topic: /edge_1/camera/depth/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 1944 | Serialization Format: cdr
                   Topic: /edge_1/camera/depth/image_rect_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1636 | Serialization Format: cdr
                   Topic: /edge_3/camera/color/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 1904 | Serialization Format: cdr
                   Topic: /edge_3/camera/color/image_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1553 | Serialization Format: cdr
                   Topic: /edge_3/camera/depth/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 1911 | Serialization Format: cdr
                   Topic: /edge_3/camera/depth/image_rect_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1569 | Serialization Format: cdr
                   Topic: /edge_5/camera/color/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 1884 | Serialization Format: cdr
                   Topic: /edge_5/camera/color/image_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1553 | Serialization Format: cdr
                   Topic: /edge_5/camera/depth/camera_info | Type: sensor_msgs/msg/CameraInfo | Count: 1899 | Serialization Format: cdr
                   Topic: /edge_5/camera/depth/image_rect_raw/compressed | Type: sensor_msgs/msg/CompressedImage | Count: 1589 | Serialization Format: cdr
                   Topic: /ouster/points | Type: sensor_msgs/msg/PointCloud2 | Count: 1278 | Serialization Format: cdr
Service:           0
Service information: 
``` 
</details>

Can only be used with a ros2 installation (Tested with `jazzy`)

Convert using:
```
python convert_rosbag.py
```


## NuScenes Export

Export `NDFDataset` to NuScenes Format (Version `v1.0-mini`)

```
python export_nuscenes.py <path/to/dataset>
```

## Hugging Face Dataset Viewer

Install the optional export dependencies:

```bash
pip install '.[viewer]'
python scripts/converters/export_hf_viewer.py /path/to/dataset /tmp/ndf-viewer \
  --workers 8 --dataset-card /path/to/existing-dataset-card.md
```

This produces embedded RGB, depth, and LiDAR preview images in Parquet shards,
with one row per 3D annotation timestamp. Scene-specific subsets and the default
`samples` subset use a `preview` browsing split. Object IDs, attributes, action,
velocity, camera timestamps, and original repository paths remain available.
Timestamps are stored as strings to preserve nanosecond precision in browsers.
The original sensor files are not copied or modified.

`--dataset-card` preserves the supplied dataset card's text and metadata while
adding the viewer configuration and column descriptions. Without that option,
merge `viewer/configs.yaml` into the Hugging Face dataset card's YAML header.
Use `--limit-per-scene 1` for a quick export check, or `--depth-scale` when stored
depth units differ from millimetres. Publish the generated output at the dataset
repository root after reviewing the previews and updated card.


## Interactive 3D previews on Hugging Face

```bash
pip install '.[viewer]'
python scripts/converters/export_hf_3d.py /path/to/dataset /tmp/ndf-3d \
  --samples-per-scene 1 --dataset-card /path/to/current-dataset-card.md
```

The export selects a representative nonempty sample per scene and produces
three self-contained GLB files: LiDAR with 3D boxes, the colored COLMAP map with
those boxes, and an overlay of both clouds with boxes. Each GLB opens in Hugging
Face's native interactive file viewer. The dataset table itself does not embed
3D models, so the generated card provides direct links and a `3d-samples` subset.
The existing 2D preview subsets are preserved.

The reconstruction is read from `map/dense_cleaned.ply`, preserving its RGB
vertex colors. It must be aligned to `base_link`; use `--map-frame` for another
calibrated frame or `--map-transform matrix.json` for an explicit 4x4 transform.
LiDAR is transformed using the dataset calibration. All layers share a final
Z-up to Y-up display rotation for glTF. Boxes retain object IDs and attributes
in their mesh metadata.

Previews use a 5 cm voxel grid, at most 60,000 map points and 30,000 LiDAR points,
and a LiDAR crop covering the map bounds plus one metre. Configure these with
`--voxel-size`, `--max-map-points`, `--max-lidar-points`, and `--lidar-margin`.
Cloud points render as small tetrahedral glyphs for broad GLB viewer support.
Original sensor data is unchanged. `sample.json` records transformations,
point counts, crop bounds and exact timestamps for each preview.
