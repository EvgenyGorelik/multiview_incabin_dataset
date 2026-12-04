# Compare NDF 3D bounding boxes

Run from the repository root in an environment with NumPy and SciPy installed
(both are project dependencies). Specify the prediction and labeled ground-truth
folders explicitly. For example, **if T7 contains predictions**:

```bash
python scripts/evaluation/compare_bboxes_3d.py \
  --predictions /run/media/evgeny/T7/ndf/beintelli_v1/bboxes_3d/ \
  --ground-truth /run/media/evgeny/ndf-data/ndf_data/beintelli_v1/bboxes_3d/ \
  --iou-threshold 0.5 \
  --output bbox_comparison
```

Swap the input paths if their roles are reversed. Inputs are read only.

Files are paired by exact JSON filename (timestamp). By default the union of
filenames is evaluated: a missing prediction file counts as no detections,
and a missing ground-truth file counts as no labels. Use `--frames common`
when only shared timestamps should be evaluated. Empty JSON lists are valid;
malformed files stop evaluation with their filename in the error message.

Boxes must use the same coordinate system and units (meters for distance
reports), with `bbox_center`, positive `bbox_size`, `bbox_rotation` in xyzw
quaternion order, and optionally `bbox_label`. Missing labels use `unknown`,
matching the repository loader. Set `--default-label human` if unlabeled boxes
are known to represent humans. The summary reports missing-label counts.
The supplied T7 folder contains 366 boxes without labels. Corners are reconstructed from geometry;
stored corners, object IDs, pose IDs, actions, and other metadata are ignored.

Matching is independent for each frame, requires identical class labels, and
uses full rotated 3D intersection-over-union, including roll and pitch. A
one-to-one assignment maximizes the number of matches at or above the IoU
threshold, then total IoU. Unmatched predictions are false positives and
unmatched labels are false negatives.

Outputs (overwritten when rerunning in the same output directory):

- `summary.json`: overall and per-class TP/FP/FN, precision, recall, F1,
  file coverage, and mean errors across matched boxes.
- `frames.csv`: detection counts and file presence for each frame.
- `matches.csv`: matched input indices (zero-based), class, 3D IoU, center
  distance, size-vector distance, and quaternion rotation error in degrees.

Errors are measured only for matched boxes. Rotation error is the shortest
relative quaternion angle (0–180 degrees), without correcting for cuboid
symmetries. Undefined metrics are JSON `null`. This evaluates detections at a
single IoU threshold; it does not compute confidence-ranked AP or tracking
metrics. Predictions outside the match threshold remain FP/FN rather than
contributing to geometry errors.
