import json

import numpy as np
import pytest

import common


def test_list_images_returns_sorted_images_only(tmp_path):
    for name in ["b.png", "a.JPG", "notes.txt", "c.jpeg"]:
        (tmp_path / name).write_bytes(b"x")

    assert [p.name for p in common.list_images(tmp_path)] == ["a.JPG", "b.png", "c.jpeg"]


def test_list_images_rejects_two_images_that_would_share_an_output_folder(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "a.png").write_bytes(b"x")

    with pytest.raises(ValueError, match="a"):
        common.list_images(tmp_path)


def test_list_images_rejects_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="No images"):
        common.list_images(tmp_path)


def test_write_obj_uses_one_based_faces_and_vertex_colors(tmp_path):
    path = tmp_path / "m.obj"
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)

    common.write_obj(path, vertices, np.array([[0, 1, 2]]), colors)

    lines = path.read_text().splitlines()
    assert lines[0].split()[0] == "v"
    assert [float(v) for v in lines[0].split()[1:]] == [0, 0, 0, 1, 0, 0]
    assert lines[-1] == "f 1 2 3"


def test_to_y_up_flips_y_and_keeps_normals_facing_the_viewer():
    # Image coordinates (y down). The upstream winding is clockwise in this frame.
    vertices = np.array([[0, 10, 0], [1, 10, 0], [0, 8, 0]], dtype=float)
    faces = np.array([[0, 1, 2]])

    flipped, new_faces = common.to_y_up(vertices, faces, height=20)

    assert flipped[:, 1].tolist() == [10, 10, 12]
    assert new_faces.tolist() == [[2, 1, 0]]
    assert vertices[2, 1] == 8, "input must not be modified"


def test_write_obj_keeps_micrometre_detail_for_meshes_in_metres(tmp_path):
    path = tmp_path / "m.obj"

    common.write_obj(path, np.array([[0.123456, -0.000002, 1.5]]), np.empty((0, 3), dtype=int))

    values = [float(v) for v in path.read_text().split()[1:]]
    assert np.allclose(values, [0.123456, -0.000002, 1.5], atol=5e-7)


def test_largest_landmarks_picks_the_face_covering_most_area():
    small = np.array([[0.0, 0.0], [10.0, 10.0]])
    big = np.array([[50.0, 50.0], [90.0, 80.0]])

    assert common.largest_landmarks([small, big, small]) == 1


@pytest.mark.parametrize("height, width, expected", [
    (4000, 3000, 0.25),
    (500, 2000, 0.5),
    (224, 224, 1.0),
])
def test_shrink_factor_limits_the_longer_side_and_never_enlarges(height, width, expected):
    assert common.shrink_factor(height, width, 1000) == expected


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 2), (4, 5, 3), (4, 5, 4)])
def test_as_rgb_gives_three_channels_for_gray_and_alpha_images(shape):
    image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)

    rgb = common.as_rgb(image)

    assert rgb.shape == (4, 5, 3)
    first = image if image.ndim == 2 else image[:, :, 0]
    assert np.array_equal(rgb[:, :, 0], first)


def test_vertex_ids_turns_flat_coordinate_indices_into_vertex_indices():
    # Vertex 2 and vertex 0 of a flattened [x0, y0, z0, x1, ...] array.
    flat = np.array([6, 7, 8, 0, 1, 2])

    assert common.vertex_ids(flat).tolist() == [2, 0]


def test_vertex_ids_follows_x_and_y_when_upstream_z_points_elsewhere():
    # bfm_noneck_v3 landmark 44 takes z from another vertex than x and y.
    flat = np.array([37149, 37150, 36263])

    assert common.vertex_ids(flat).tolist() == [12383]


def test_vertex_ids_rejects_indices_that_are_not_whole_vertices():
    with pytest.raises(ValueError):
        common.vertex_ids(np.array([1, 2, 3]))


def test_largest_box_picks_biggest_area():
    boxes = [[0, 0, 10, 10, 0.99], [0, 0, 30, 20, 0.6], [5, 5, 6, 6, 0.9]]

    assert common.largest_box(boxes) == boxes[1]


def test_run_images_writes_meta_and_continues_after_a_failure(tmp_path):
    images = [tmp_path / "bad.jpg", tmp_path / "good.jpg"]
    out = tmp_path / "out"

    def process(image_path, out_dir):
        if image_path.stem == "bad":
            raise RuntimeError("No face detected")
        (out_dir / "mesh.obj").write_text("v 0 0 0\n")

    failed = common.run_images(images, out, process, {"method": "m", "device": "cpu"})

    assert failed == ["bad"]
    good = json.loads((out / "good" / "meta.json").read_text())
    bad = json.loads((out / "bad" / "meta.json").read_text())
    assert good["status"] == "ok" and good["method"] == "m" and good["runtime_s"] >= 0
    assert bad["status"] == "failed" and "No face detected" in bad["error"]


def test_run_images_removes_stale_results_from_an_earlier_run(tmp_path):
    out = tmp_path / "out"
    (out / "a").mkdir(parents=True)
    for name in ["mesh.obj", "mesh_norm.obj", "views.png", "textured.obj", "textured.mtl", "textured.png"]:
        (out / "a" / name).write_text("old")

    def process(image_path, out_dir):
        raise RuntimeError("boom")

    common.run_images([tmp_path / "a.jpg"], out, process, {"method": "m", "device": "cpu"})

    assert sorted(p.name for p in (out / "a").iterdir()) == ["meta.json"]
