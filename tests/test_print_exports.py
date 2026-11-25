"""3D print export: saved masks to closed, outward meshes in patient LPS mm, and the files a slicer reads.

Synthetic arrays only. A mask's voxel boundary is the reference: with no smoothing every vertex is a
voxel corner, so positions and volumes are exact.
"""

import io
import itertools
import struct
import xml.etree.ElementTree as ET
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pytest

from scan3d import print_meshes
from scan3d.api import create_app
from scan3d.config import Settings

CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
LPS = np.array([-1.0, -1.0, 1.0])
ISOTROPIC = np.diag([1.0, 1.0, 1.0, 1.0])


def rotation(axis, degrees):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.radians(degrees)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def affine(matrix, origin):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = matrix, origin
    return result


# A reflected grid (det < 0, as a radiological left-right flip gives) and an oblique, sheared one.
REFLECTED = affine(np.diag([-0.8, 0.9, 2.0]), [100.0, -50.0, -300.0])
OBLIQUE = affine(rotation([1, 2, 3], 30) @ np.array([[0.7, 0.1, 0.0], [0.0, 0.8, 0.2], [0.0, 0.0, 1.5]]), [-20.0, 35.0, -410.0])


def box(shape, low, high):
    mask = np.zeros(shape, bool)
    mask[tuple(slice(a, b + 1) for a, b in zip(low, high))] = True
    return mask


def segment(identifier, mask, name=None, filament=1):
    return {"id": identifier, "name": name or identifier, "color": "#c08040", "filament": filament, "mask": mask}


def build(segments, grid=ISOTROPIC, **options):
    options = {"smoothing": "none", "resolve_overlaps": True, **options}
    return print_meshes.build(segments, lambda item: item["mask"], grid, **options)


def volume(points, faces):
    a, b, c = (points[faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def assert_closed(faces):
    """Each edge is used by exactly two triangles, once in each direction: closed and consistently oriented."""
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = {tuple(edge) for edge in directed.tolist()}
    assert len(edges) == len(directed), "an edge is used twice in the same direction"
    assert all((b, a) in edges for a, b in edges), "an edge has only one triangle"


def voxel_volume(grid):
    return abs(np.linalg.det(grid[:3, :3]))


def to_index(points, grid):
    return (points * LPS - grid[:3, 3]) @ np.linalg.inv(grid[:3, :3]).T


def rotations(cycle):
    return {cycle[i:] + cycle[:i] for i in range(3)}


def triangles(part):
    """Each triangle as a frozenset of its vertex coordinates, with its cyclic order kept beside it."""
    return {frozenset(map(tuple, part.points[face])): tuple(map(tuple, part.points[face])) for face in part.faces}


@pytest.mark.parametrize("grid", [REFLECTED, OBLIQUE], ids=["reflected", "oblique"])
def test_vertices_are_voxel_corners_in_patient_lps_mm(grid):
    low, high = np.array([2, 3, 1]), np.array([6, 8, 4])
    mask = box((10, 12, 9), low, high)
    (part,) = build([segment("a", mask)], grid).parts
    index = to_index(part.points, grid)
    # The surface is the voxel boundary: half a voxel outside the outermost voxel centres.
    assert np.allclose(index.min(axis=0), low - 0.5) and np.allclose(index.max(axis=0), high + 0.5)
    assert np.allclose(index - 0.5, np.round(index - 0.5), atol=1e-9)
    for corner in itertools.product(*zip(low - 0.5, high + 0.5)):
        expected = (grid[:3, :3] @ corner + grid[:3, 3]) * LPS
        assert np.min(np.linalg.norm(part.points - expected, axis=1)) < 1e-9
    assert_closed(part.faces)
    assert volume(part.points, part.faces) == pytest.approx(mask.sum() * voxel_volume(grid), rel=1e-9)


@pytest.mark.parametrize("smoothing", ["none", "light", "strong"])
def test_touching_segments_share_one_boundary_and_the_union_has_no_inner_wall(smoothing):
    shape = (10, 10, 12)
    lower, upper = box(shape, (2, 2, 2), (5, 5, 4)), box(shape, (2, 2, 5), (5, 5, 7))
    built = build([segment("lower", lower), segment("upper", upper)], OBLIQUE, smoothing=smoothing)
    a, b = built.parts
    faces_a, faces_b = triangles(a), triangles(b)
    wall = faces_a.keys() & faces_b.keys()
    # The 4 x 4 voxel faces where the boxes touch, two triangles each, in both parts with the same vertices.
    assert len(wall) == 32
    for key in wall:
        # Opposite windings: each part's copy faces out of that part.
        assert faces_b[key] in rotations(faces_a[key][::-1])
    shell = print_meshes.Part("combined", "combined", "#ffffff", 1, *built.shell)
    assert not triangles(shell).keys() & wall
    # Every face of a part is on the union's shell or on the shared wall, never both.
    assert len(a.faces) + len(b.faces) - 2 * len(wall) == len(shell.faces)
    for part in (a, b, shell):
        assert_closed(part.faces)
    if smoothing == "none":
        # A 4 x 4 x 6 voxel box has 128 voxel faces.
        assert len(shell.faces) == 256
        assert volume(*built.shell) == pytest.approx((lower | upper).sum() * voxel_volume(OBLIQUE), rel=1e-9)


def test_an_overlap_goes_to_the_higher_ranked_segment():
    shape = (12, 12, 12)
    first, second = box(shape, (2, 2, 2), (6, 6, 6)), box(shape, (4, 4, 4), (8, 8, 8))
    unit = voxel_volume(REFLECTED)
    ranked = build([segment("second", second), segment("first", first)], REFLECTED)
    assert [part.id for part in ranked.parts] == ["second", "first"]
    assert volume(ranked.parts[0].points, ranked.parts[0].faces) == pytest.approx(second.sum() * unit)
    assert volume(ranked.parts[1].points, ranked.parts[1].faces) == pytest.approx((first & ~second).sum() * unit)
    # Without resolving, each part keeps every voxel, and the single-colour file is both parts together.
    overlapping = build([segment("second", second), segment("first", first)], REFLECTED, resolve_overlaps=False)
    assert [volume(part.points, part.faces) for part in overlapping.parts] == pytest.approx([second.sum() * unit, first.sum() * unit])
    assert len(overlapping.shell[1]) == sum(len(part.faces) for part in overlapping.parts)


def test_a_segment_left_empty_by_ranking_is_skipped():
    shape = (12, 12, 12)
    outer, inner = box(shape, (2, 2, 2), (9, 9, 9)), box(shape, (4, 4, 4), (6, 6, 6))
    built = build([segment("outer", outer, "Outer"), segment("inner", inner, "Inner")])
    assert [part.id for part in built.parts] == ["outer"] and built.skipped == ["Inner"]
    # Ranked the other way, both print: the inner one inside a hollow outer one.
    assert [part.id for part in build([segment("inner", inner), segment("outer", outer)]).parts] == ["inner", "outer"]
    with pytest.raises(ValueError, match="nothing to print"):
        build([segment("empty", np.zeros(shape, bool), "Empty")])


@pytest.mark.parametrize("smoothing, volume_error, reach", [("light", 0.05, 0.25), ("strong", 0.09, 0.5)])
def test_smoothing_stays_near_the_mask(smoothing, volume_error, reach):
    """A 12 mm sphere on an oblique 0.8 x 0.8 x 2 mm grid.

    Accepted: the volume within 5% (light) or 9% (strong) of the mask's voxel volume, and every
    vertex within a quarter voxel (light) or half a voxel (strong), along each voxel axis, of the
    voxel corner it starts from.
    """
    spacing = np.array([0.8, 0.8, 2.0])
    grid = affine(rotation([0, 1, 1], 20) @ np.diag(spacing), [10.0, -5.0, 40.0])
    shape = np.ceil(24 / spacing).astype(int) + 4
    centre = (shape - 1) / 2
    index = np.indices(shape).reshape(3, -1).T
    sphere = (np.linalg.norm((index - centre) * spacing, axis=1) <= 12).reshape(shape)
    (blocky,) = build([segment("sphere", sphere)], grid).parts
    (smooth,) = build([segment("sphere", sphere)], grid, smoothing=smoothing).parts
    assert_closed(smooth.faces)
    exact = sphere.sum() * voxel_volume(grid)
    assert abs(volume(smooth.points, smooth.faces) / exact - 1) < volume_error
    assert smooth.points.shape == blocky.points.shape
    moved = np.abs(to_index(smooth.points, grid) - to_index(blocky.points, grid))
    assert moved.max() <= reach + 1e-4 and moved.max() > 0.1


def test_light_smoothing_keeps_a_vessel_one_voxel_across():
    """Light moves no vertex past a quarter voxel, so a one-voxel line keeps half its width; strong can flatten it."""
    mask = np.zeros((7, 7, 40), bool)
    mask[3, 3, 2:-2] = True
    (light,) = build([segment("vessel", mask)], OBLIQUE, smoothing="light").parts
    assert_closed(light.faces)
    across = np.abs(to_index(light.points, OBLIQUE)[:, :2] - 3)
    assert across.min() >= 0.25 - 1e-4
    assert volume(light.points, light.faces) > 0.2 * mask.sum() * voxel_volume(OBLIQUE)


def read_stl(body):
    header, count = body[:80], struct.unpack("<I", body[80:84])[0]
    records = np.frombuffer(body[84:], dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    assert len(body) == 84 + 50 * count and len(records) == count
    return header, records


def test_3mf_holds_one_named_part_per_segment_with_its_filament(tmp_path):
    shape = (10, 10, 12)
    built = build(
        [segment("a", box(shape, (2, 2, 2), (5, 5, 4)), 'Liver & "left" <lobe>', 3), segment("b", box(shape, (2, 2, 5), (5, 5, 7)), "Kidney", 2)],
        OBLIQUE,
    )
    path = tmp_path / "print.3mf"
    report = print_meshes.write("3mf", built, path)
    assert report["bytes"] == path.stat().st_size
    assert report["triangles"] == sum(len(part.faces) for part in built.parts) == sum(item["triangles"] for item in report["parts"])
    with zipfile.ZipFile(path) as package:
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model", "Metadata/model_settings.config"} <= set(package.namelist())
        model = ET.fromstring(package.read("3D/3dmodel.model"))
        config = ET.fromstring(package.read("Metadata/model_settings.config"))
        assert "/3D/3dmodel.model" in package.read("_rels/.rels").decode()
        # Streamed entries are ZIP64: without it, zipfile refuses to close one past 2 GiB.
        assert package.getinfo("3D/3dmodel.model").extract_version >= zipfile.ZIP64_VERSION
    assert model.get("unit") == "millimeter"
    # Never a slicer's own name: Bambu Studio 2.9.2 crashed reading a file that claimed to be its own.
    assert [item.text for item in model.iter(CORE + "metadata") if item.get("name") == "Application"] == ["3DScan"]
    objects = {item.get("id"): item for item in model.iter(CORE + "object")}
    (item,) = model.iter(CORE + "item")
    parent = objects[item.get("objectid")]
    components = [component.get("objectid") for component in parent.iter(CORE + "component")]
    assert [objects[identifier].get("name") for identifier in components] == ['Liver & "left" <lobe>', "Kidney"]
    (settings,) = config.findall("object")
    assert settings.get("id") == parent.get("id")
    parts = settings.findall("part")
    assert [part.get("id") for part in parts] == components
    assert [part.get("subtype") for part in parts] == ["normal_part", "normal_part"]
    metadata = [{entry.get("key"): entry.get("value") for entry in part.findall("metadata")} for part in parts]
    assert metadata == [{"name": 'Liver & "left" <lobe>', "extruder": "3"}, {"name": "Kidney", "extruder": "2"}]
    for identifier, expected in zip(components, built.parts):
        mesh = objects[identifier].find(CORE + "mesh")
        points = np.array([[float(vertex.get(axis)) for axis in "xyz"] for vertex in mesh.iter(CORE + "vertex")])
        faces = np.array([[int(triangle.get(key)) for key in ("v1", "v2", "v3")] for triangle in mesh.iter(CORE + "triangle")])
        assert_closed(faces)
        assert volume(points, faces) == pytest.approx(volume(expected.points, expected.faces), rel=1e-4)


def test_stl_files_name_only_the_segment(tmp_path):
    shape = (12, 12, 12)
    built = build(
        [
            segment("a", box(shape, (1, 1, 1), (3, 3, 3)), "Left kidney"),
            segment("b", box(shape, (5, 5, 5), (7, 7, 7)), "Left kidney"),
            segment("c", box(shape, (8, 1, 1), (10, 3, 3)), "a/b: c"),
        ],
        REFLECTED,
    )
    zipped = tmp_path / "parts.zip"
    report = print_meshes.write("stl_zip", built, zipped)
    with zipfile.ZipFile(zipped) as package:
        assert package.namelist() == ["Left kidney.stl", "Left kidney 2.stl", "a_b_ c.stl"]
        assert all(item.extract_version >= zipfile.ZIP64_VERSION for item in package.infolist())
        header, records = read_stl(package.read("Left kidney 2.stl"))
    assert header.rstrip(b" \0") == b"3DScan Left kidney LPS mm"
    assert len(records) == len(built.parts[1].faces) == report["parts"][1]["triangles"]
    assert np.allclose(records["vertices"], built.parts[1].points[built.parts[1].faces], atol=1e-4)
    assert np.allclose(np.linalg.norm(records["normal"], axis=1), 1, atol=1e-5)
    single = tmp_path / "combined.stl"
    report = print_meshes.write("stl", built, single)
    header, records = read_stl(single.read_bytes())
    assert header.rstrip(b" \0") == b"3DScan combined LPS mm"
    assert len(records) == report["triangles"] == len(built.shell[1])
    # Facet normals follow the winding, which faces out of the solid.
    cross = np.cross(records["vertices"][:, 1] - records["vertices"][:, 0], records["vertices"][:, 2] - records["vertices"][:, 0])
    assert np.all(np.einsum("ij,ij->i", cross, records["normal"]) > 0)
    assert report["bytes"] == single.stat().st_size


@pytest.fixture
def demo(tmp_path):
    """The synthetic demo phantom behind the API, with no worker lanes: each test runs the job itself."""
    app = create_app(Settings(tmp_path / "data", (tmp_path,), web_dir=tmp_path / "dist"))
    http = TestClient(app, base_url="http://127.0.0.1")
    case = http.post("/api/cases/demo").json()
    yield http, app.state.service, f"/api/cases/{case['id']}/revisions/{case['active_revision_id']}/print-export"
    http.close()


def run_job(service, job):
    claimed = service.store.claim("cpu")
    assert claimed["id"] == job["id"]
    service.execute(claimed)
    return service.store.get("jobs", job["id"])


def test_api_prints_the_demo_phantom_as_a_3mf(demo):
    http, service, endpoint = demo
    assert http.get(endpoint).json() == {"available": True, "exports": []}
    body = {
        "format": "3mf",
        "smoothing": "light",
        "resolve_overlaps": True,
        "structures": [{"id": "synthetic:liver", "filament": 2}, {"id": "synthetic:lung_right", "filament": 3}, {"id": "synthetic:spine"}],
    }
    job = http.post(endpoint, json=body).json()
    assert job["kind"] == "print_file_export" and job["status"] == "queued" and "payload" not in job
    finished = run_job(service, job)
    assert finished["status"] == "completed", finished
    result = finished["result"]
    assert result["format"] == "3mf" and result["skipped"] == []
    # The request, so a reloaded dialog can tell which settings made the file.
    assert result["structures"] == [{"filament": 1, **item} for item in body["structures"]]
    assert [(part["name"], part["filament"]) for part in result["parts"]] == [("Liver", 2), ("Right lung", 3), ("Spine", 1)]
    assert result["triangles"] == sum(part["triangles"] for part in result["parts"]) > 0
    assert [item["id"] for item in http.get(endpoint).json()["exports"]] == [job["id"]]
    response = http.get(f"{endpoint}/{job['id']}/file")
    assert response.status_code == 200 and response.headers["content-type"] == "model/3mf"
    revision_id = endpoint.split("/")[-2]
    assert f'filename="scan3d-print-{revision_id[:8]}-{job["id"][-8:]}.3mf"' in response.headers["content-disposition"]
    # Sent as stored, with its length, so the browser shows download progress.
    assert "content-encoding" not in response.headers and response.headers["content-length"] == str(result["bytes"])
    assert len(response.content) == result["bytes"]
    with zipfile.ZipFile(io.BytesIO(response.content)) as package:
        names = [item.get("name") for item in ET.fromstring(package.read("3D/3dmodel.model")).iter(CORE + "object")]
    assert names == ["Liver", "Right lung", "Spine", "3DScan segments"]
    # Only a finished export of this revision is served.
    assert http.get(f"{endpoint}/{'0' * 32}/file").status_code == 404
    assert http.get(f"{endpoint}/not-an-export/file").status_code == 404


def test_api_refuses_what_it_cannot_print(demo):
    http, service, endpoint = demo
    good = {"format": "stl", "smoothing": "none", "resolve_overlaps": True, "structures": [{"id": "synthetic:liver"}]}
    candidate = endpoint.replace("/revisions/", "/revisions/review-")
    assert http.post(candidate, json=good).status_code == 400
    assert http.post(endpoint, json={**good, "structures": [{"id": "synthetic:heart"}]}).status_code == 400
    for wrong in (
        {"structures": [{"id": "synthetic:liver"}, {"id": "synthetic:liver"}]},
        {"structures": [{"id": "synthetic:liver", "filament": 17}]},
        {"structures": []},
        {"format": "obj"},
        {"scale": 2},
    ):
        assert http.post(endpoint, json={**good, **wrong}).status_code == 422, wrong
    assert not service.store.list("jobs", endpoint.split("/")[3])


def test_a_restart_fails_a_running_export_and_keeps_a_queued_one(demo):
    http, service, endpoint = demo
    body = {"format": "stl_zip", "smoothing": "none", "resolve_overlaps": False, "structures": [{"id": "synthetic:aorta"}]}
    first = http.post(endpoint, json=body).json()
    queued = http.post(endpoint, json=body).json()
    running = service.store.claim("cpu")
    assert running["id"] == first["id"]
    partial = service.settings.data_dir / "cases" / running["case_id"] / "print-exports" / running["id"]
    partial.mkdir(parents=True)
    # What the service does when it starts after a hard stop, with no lane to run the queued one.
    service.start(lanes=())
    service.worker_lock.close()
    interrupted = service.store.get("jobs", running["id"])
    assert interrupted["status"] == "failed" and interrupted["error"] == "Export interrupted. Start the export again."
    assert not partial.exists()
    assert run_job(service, queued)["status"] == "completed"
    cancelled = http.post(f"/api/jobs/{http.post(endpoint, json=body).json()['id']}/cancel").json()
    assert cancelled["status"] == "cancelled" and service.store.claim("cpu") is None
