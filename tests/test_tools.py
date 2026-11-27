import json

import numpy as np
import trimesh
from PIL import Image

import compare
import normalize_mesh
import render_preview


def rotation(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (np.cos, np.sin))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


def canonical_68():
    points = np.zeros((68, 3))
    points[normalize_mesh.RIGID] = normalize_mesh.TEMPLATE
    return points


def posed(points):
    return 137.0 * points @ rotation(0.9, -0.4, 0.3).T + np.array([320.0, 240.0, -50.0])


def test_template_is_in_normalized_units():
    points = canonical_68()

    assert np.allclose(points[30], 0)
    assert np.isclose(np.linalg.norm(points[45] - points[36]), 1.0)


def test_normalize_undoes_pose_scale_and_translation():
    canonical = canonical_68()
    extra = np.array([[0.1, 0.9, -0.3], [-0.4, -0.7, -0.5]])

    vertices = normalize_mesh.normalize(posed(extra), posed(canonical))

    assert np.allclose(vertices, extra, atol=1e-6)


def test_normalize_ignores_expression_landmarks():
    canonical = canonical_68()
    open_mouth = canonical.copy()
    open_mouth[48:68] += [0.0, -0.6, 0.2]
    open_mouth[0:17] += [0.0, -0.4, 0.0]
    extra = np.array([[0.1, 0.9, -0.3]])

    vertices = normalize_mesh.normalize(posed(extra), posed(open_mouth))

    assert np.allclose(vertices, extra, atol=1e-6)


def test_normalize_never_mirrors_the_mesh():
    mirrored = canonical_68() * [1.0, 1.0, -1.0]

    rot = normalize_mesh.fit_rotation(mirrored[normalize_mesh.RIGID], normalize_mesh.TEMPLATE)

    assert np.isclose(np.linalg.det(rot), 1.0)


def write_sample_output(folder, status="ok", runtime=0.5):
    folder.mkdir(parents=True)
    meta = {"status": status, "runtime_s": runtime, "device": "cpu"}
    (folder / "meta.json").write_text(json.dumps(meta))


def test_normalize_folder_writes_normalized_mesh_with_same_faces(tmp_path):
    folder = tmp_path / "m" / "a"
    write_sample_output(folder)
    mesh = trimesh.creation.box()
    mesh.apply_scale(100)
    mesh.export(folder / "mesh.obj")
    (folder / "params.json").write_text(json.dumps({"landmarks_68": posed(canonical_68()).tolist()}))

    done = normalize_mesh.normalize_outputs(tmp_path)

    out = trimesh.load(folder / "mesh_norm.obj", process=False)
    assert done == [folder]
    assert len(out.faces) == len(mesh.faces)
    assert np.abs(out.vertices).max() < 10


def foreground(image):
    return np.any(np.asarray(image.convert("RGB")) != 255, axis=2)


def sphere(center):
    mesh = trimesh.creation.icosphere(radius=0.25)
    mesh.apply_translation(center)
    return mesh


def test_render_views_are_y_up():
    front = render_preview.render_views(sphere([0.0, 1.0, -0.5]), size=200)[0]

    rows = np.nonzero(foreground(front))[0]
    assert rows.size > 0 and rows.mean() < 80


def test_render_views_turn_a_forward_point_to_the_side():
    front, quarter, profile = render_preview.render_views(sphere([0.0, 0.0, 0.5]), size=200)

    centers = [np.nonzero(foreground(v))[1].mean() for v in (front, quarter, profile)]
    assert abs(centers[0] - 100) < 5
    assert centers[0] < centers[1] < centers[2]


def test_render_views_fit_a_whole_head_in_every_view():
    # Extent of the DECA full heads after normalization, measured on the sample images.
    low, high = np.array([-1.25, -1.9, -2.8]), np.array([1.25, 1.8, 0.0])
    head = trimesh.creation.box(extents=high - low)
    head.apply_translation((high + low) / 2)

    for view in render_preview.render_views(head, size=200):
        mask = foreground(view)
        assert mask.any()
        edges = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
        assert not edges.any()


def test_collect_lists_every_method_and_image_and_skips_the_compare_folder(tmp_path):
    write_sample_output(tmp_path / "3ddfa" / "a")
    write_sample_output(tmp_path / "3ddfa" / "b", status="failed")
    write_sample_output(tmp_path / "deca" / "a")
    (tmp_path / "compare").mkdir()

    methods, images, metas = compare.collect(tmp_path)

    assert methods == ["3ddfa", "deca"]
    assert images == ["a", "b"]
    assert metas[("3ddfa", "b")]["status"] == "failed"
    assert ("deca", "b") not in metas


def test_timing_table_shows_failures_gaps_and_the_mean_of_successes(tmp_path):
    write_sample_output(tmp_path / "3ddfa" / "a", runtime=1.0)
    write_sample_output(tmp_path / "3ddfa" / "b", runtime=3.0)
    write_sample_output(tmp_path / "deca" / "a", status="failed", runtime=9.0)

    table = compare.timing_table(*compare.collect(tmp_path))

    assert "| a | 1.00 (cpu) | failed |" in table
    assert "| b | 3.00 (cpu) | - |" in table
    assert "| mean | 2.00 | - |" in table


def test_build_grid_has_one_row_per_image_even_when_views_are_missing(tmp_path):
    for name in ["a", "b"]:
        write_sample_output(tmp_path / "3ddfa" / name)
    Image.new("RGB", (900, 300), "gray").save(tmp_path / "3ddfa" / "a" / "views.png")

    grid = compare.build_grid(tmp_path, *compare.collect(tmp_path)[:2])

    assert grid.height == compare.HEADER + 2 * compare.CELL
    assert grid.width == compare.LABEL + 4 * compare.CELL
