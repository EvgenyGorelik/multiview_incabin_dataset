"""Colored point-cloud and 3D-box geometry for portable interactive GLB previews."""

import numpy as np
from plyfile import PlyData

from ndf_dataset.geometry.transforms import transform_pointcloud
from .previews import EDGES

BOX_COLORS = ((255, 202, 58, 255), (255, 110, 110, 255), (160, 235, 90, 255),
              (195, 145, 255, 255), (255, 160, 80, 255))


def sample_cloud(points, colors, maximum, voxel_size=.05):
    """Deterministically reduce a cloud while preserving point/color pairing."""
    if maximum < 1 or not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('Point limit and voxel size must be positive')
    points = np.asarray(points, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError('Expected matching Nx3 points and RGB colors')
    valid = np.isfinite(points).all(axis=1)
    points, colors = points[valid], colors[valid]
    if len(points):
        keys = np.floor(points / voxel_size).astype(np.int64)
        _, indices = np.unique(keys, axis=0, return_index=True)
        indices.sort()
        if len(indices) > maximum:
            indices = indices[np.linspace(0, len(indices) - 1, maximum, dtype=int)]
        points, colors = points[indices], colors[indices]
    return points, colors


def load_colmap_cloud(path):
    """Read XYZ and original vertex colors from a COLMAP/Open3D PLY export."""
    vertices = PlyData.read(str(path))['vertex']
    points = np.column_stack([vertices[axis] for axis in ('x', 'y', 'z')])
    fields = vertices.data.dtype.names
    if all(channel in fields for channel in ('red', 'green', 'blue')):
        colors = np.column_stack([vertices[channel] for channel in ('red', 'green', 'blue')])
    else:
        colors = np.full(points.shape, 180, dtype=np.uint8)
    return points, colors


def point_glyph_mesh(points, colors, radius=.012):
    """Use small tetrahedra so GLB viewers render clouds without POINTS support."""
    import trimesh
    if radius <= 0:
        raise ValueError('Point radius must be positive')
    offsets = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    offsets = offsets * (radius / np.sqrt(3))
    vertices = (np.asarray(points)[:, None, :] + offsets).reshape(-1, 3)
    tetra_faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    faces = (tetra_faces[None] + 4 * np.arange(len(points))[:, None, None]).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    rgba = np.column_stack([colors, np.full(len(colors), 255, dtype=np.uint8)])
    mesh.visual.vertex_colors = np.repeat(rgba, 4, axis=0)
    return mesh


def box_wire_mesh(box, color, radius=.014):
    """Represent box edges as thin cylinders, retaining identity in GLB metadata."""
    import trimesh
    edges = []
    for start, end in EDGES:
        segment = np.asarray(box.bbox_corners)[[start, end]]
        if np.isfinite(segment).all() and np.linalg.norm(segment[1] - segment[0]) > 1e-8:
            edges.append(trimesh.creation.cylinder(radius=radius, segment=segment, sections=6))
    if not edges:
        raise ValueError(f'Box {box.obj_id} has no finite, nonzero edges')
    mesh = trimesh.util.concatenate(edges)
    mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
    mesh.metadata = {'obj_id': box.obj_id, 'label': box.bbox_label,
                     'attribute': box.attr, 'action': box.action,
                     'center_base_link': box.bbox_center.tolist(),
                     'corners_base_link': box.bbox_corners.tolist()}
    return mesh


def export_glb(path, layers, boxes, metadata):
    """Export named cloud layers and boxes, converting Z-up base_link to glTF Y-up."""
    import trimesh
    from trimesh.exchange.gltf import export_glb as serialize_glb
    scene = trimesh.Scene()
    for name, mesh in layers.items():
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    for index, box in enumerate(boxes):
        name = f'bbox_obj_{box.obj_id}_{index}'
        mesh = box_wire_mesh(box, BOX_COLORS[index % len(BOX_COLORS)])
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    scene.metadata = dict(metadata, source_frame='base_link', source_up_axis='Z',
                          gltf_up_axis='Y', units='metres')
    scene.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))

    def unlit(tree):
        tree['materials'] = [{'name': 'Unlit vertex colors', 'doubleSided': True,
            'extensions': {'KHR_materials_unlit': {}},
            'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1],
                                    'metallicFactor': 0, 'roughnessFactor': 1}}]
        for mesh in tree.get('meshes', []):
            for primitive in mesh['primitives']:
                primitive['material'] = 0
        tree['extensionsUsed'] = list(dict.fromkeys(tree.get('extensionsUsed', []) + ['KHR_materials_unlit']))

    path.write_bytes(serialize_glb(scene, include_normals=False, tree_postprocessor=unlit))
