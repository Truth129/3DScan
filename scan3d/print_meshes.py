"""Printable surfaces of a saved revision's masks, and the 3MF and STL files a slicer reads.

Masks are authoritative: each part is contoured from its binary mask on the reference grid, never
from a display mesh. Surface nets (`vtkSurfaceNets3D`) run over one label map, so segments that
touch share exactly one boundary, with no gap and no overlap, and every part is closed. Smoothing
runs in voxel index space scaled by each axis's length, so thick slices smooth in about millimetres,
and each vertex stays within a quarter voxel (light) or half a voxel (strong) along each axis of the
voxel corner it starts from. Vertices
then map exactly to patient millimetres with the full affine, oblique, reflected and sheared grids
included, and are written in LPS, the frame most DICOM tools use. Files name the segment and the
frame only: no patient detail, path or identifier.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import struct
from xml.sax.saxutils import escape
import zipfile

import numpy as np

from .fileio import atomic_destination
from .imaging import _foreground_bounds

# Constrained Laplacian iterations, and the width in voxels of the box each vertex stays inside,
# centred on the voxel corner it starts from. Light's quarter voxel each way keeps a vessel one voxel
# across at half its width; strong's half voxel lets opposite walls meet at the voxel centre.
SMOOTHING = {"none": (0, 0.0), "light": (8, 0.5), "strong": (24, 1.0)}
FORMATS = {"3mf": ("model/3mf", "3mf"), "stl_zip": ("application/zip", "zip"), "stl": ("model/stl", "stl")}
_LPS = np.array([-1.0, -1.0, 1.0])  # from RAS; a rotation, so windings stay outward
_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_OBJECT = "3DScan segments"
# A fixed date, so the same surfaces always package as the same bytes.
_EPOCH = (1980, 1, 1, 0, 0, 0)
_CHUNK = 1 << 16
_STL = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


@dataclass
class Part:
    id: str
    name: str
    color: str
    filament: int
    points: np.ndarray  # (n, 3) float64, patient LPS mm
    faces: np.ndarray  # (m, 3) int64, wound outward


@dataclass
class Built:
    parts: list[Part]  # in rank order, empty segments left out
    skipped: list[str]  # names of segments with no voxel left to print
    shell: tuple[np.ndarray, np.ndarray]  # the single-colour surface: points and faces
    shell_counts: list[int]  # each part's triangles in that surface


def build(structures, load, affine, *, smoothing, resolve_overlaps, stage=None):
    """Parts of `structures` in rank order, highest first. `load(structure)` returns its boolean mask on the grid of `affine`.

    Masks are read one at a time and kept only as their packed foreground boxes.
    """
    if smoothing not in SMOOTHING:
        raise ValueError("Smoothing must be none, light or strong")
    affine = np.asarray(affine, dtype=np.float64)
    crops = []
    for structure in structures:
        mask = np.asarray(load(structure), dtype=bool)
        bounds = _foreground_bounds(mask)
        if bounds is None:
            crops.append(None)
            continue
        cropped = mask[tuple(slice(a, b + 1) for a, b in zip(*bounds))]
        crops.append((bounds[0], cropped.shape, np.packbits(cropped, axis=None)))
        del mask, cropped
    if not any(crop is not None for crop in crops):
        raise ValueError("Every chosen segment is empty, so there is nothing to print.")
    if stage:
        stage("Building surfaces")
    smoothing = SMOOTHING[smoothing]
    # None places vertices on exact voxel corners, so it needs no scaled space.
    spacing = np.linalg.norm(affine[:3, :3], axis=0) if smoothing[0] else np.ones(3)
    flip = np.linalg.det(affine[:3, :3]) < 0
    surfaces = _resolved if resolve_overlaps else _separate
    return surfaces(structures, crops, affine, spacing, smoothing, flip)


def _unpack(crop):
    _, shape, packed = crop
    return np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)


def _resolved(structures, crops, affine, spacing, smoothing, flip):
    """One label map painted in rank order, so the higher-ranked segment keeps a shared voxel."""
    present = [crop for crop in crops if crop is not None]
    low = np.min([crop[0] for crop in present], axis=0)
    high = np.max([crop[0] + np.array(crop[1]) - 1 for crop in present], axis=0)
    # One voxel of background all round, so every surface closes. VTK reads Fortran order without a copy.
    labels = np.zeros(tuple(high - low + 3), dtype=np.uint16, order="F")
    # Highest rank first, each into voxels still free, so each count is what the segment keeps
    # without a pass over the whole map.
    counts = [0] * len(structures)
    for rank, crop in enumerate(crops):
        if crop is not None:
            start = crop[0] - low + 1
            region = labels[tuple(slice(a, a + n) for a, n in zip(start, crop[1]))]
            free = _unpack(crop) & (region == 0)
            region[free] = rank + 1
            counts[rank] = int(np.count_nonzero(free))
    kept = [rank for rank in range(len(structures)) if counts[rank]]
    points, faces, pairs = _nets(labels, [rank + 1 for rank in kept], spacing, smoothing)
    del labels
    points = _patient(points, spacing, low - 1, affine)
    if flip:
        faces = faces[:, [0, 2, 1]]
    parts, shares = [], []
    outside = (pairs[:, 0] == 0) | (pairs[:, 1] == 0)
    for rank in kept:
        label = rank + 1
        selected = (pairs[:, 0] == label) | (pairs[:, 1] == label)
        # Surface nets wind each face from its first label towards its second.
        parts.append(_part(structures[rank], points, _outward(faces[selected], pairs[selected, 1] == label)))
        shares.append(int((selected & outside).sum()))
    shell = _compact(points, _outward(faces[outside], pairs[outside, 0] == 0))
    skipped = [_name(structures[rank]) for rank in range(len(structures)) if not counts[rank]]
    return Built(parts, skipped, shell, shares)


def _separate(structures, crops, affine, spacing, smoothing, flip):
    """Each segment alone, so parts may overlap; the single-colour surface is all of them together."""
    parts, skipped = [], []
    for structure, crop in zip(structures, crops):
        if crop is None:
            skipped.append(_name(structure))
            continue
        labels = np.pad(_unpack(crop).astype(np.uint16), 1)
        points, faces, _ = _nets(labels, [1], spacing, smoothing)
        points = _patient(points, spacing, crop[0] - 1, affine)
        parts.append(_part(structure, points, faces[:, [0, 2, 1]] if flip else faces))
    offsets = np.cumsum([0] + [len(part.points) for part in parts])
    shell = np.concatenate([part.points for part in parts]), np.concatenate([part.faces + offset for part, offset in zip(parts, offsets)])
    return Built(parts, skipped, shell, [len(part.faces) for part in parts])


def _nets(labels, values, spacing, smoothing):
    """Surface nets over a label map: points in scaled index space, triangles, and each face's two labels."""
    # VTK is imported in the job, never at API startup.
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkSurfaceNets3D

    from .surfaces import _configure_smp

    _configure_smp()
    image = vtkImageData()
    image.SetDimensions(*labels.shape)
    image.SetSpacing(*spacing)
    image.SetOrigin(0, 0, 0)
    # A view of a Fortran-ordered map, which the VTK array keeps alive.
    image.GetPointData().SetScalars(numpy_to_vtk(labels.ravel(order="F"), deep=False))
    nets = vtkSurfaceNets3D()
    nets.SetInputData(image)
    for index, value in enumerate(values):
        nets.SetValue(index, value)
    nets.SetBackgroundLabel(0)
    nets.SetOutputMeshTypeToTriangles()
    iterations, box = smoothing
    if iterations:
        nets.SmoothingOn()
        nets.SetNumberOfIterations(iterations)
        # Each vertex stays in a box `box` voxels wide, centred where it starts.
        nets.AutomaticSmoothingConstraintsOn()
        nets.SetConstraintStrategyToConstraintBox()
        nets.SetConstraintScale(box)
    else:
        nets.SmoothingOff()
    nets.Update()
    output = nets.GetOutput()
    if not output.GetNumberOfPolys():
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), np.empty((0, 2), dtype=np.int64)
    points = vtk_to_numpy(output.GetPoints().GetData()).astype(np.float64)
    faces = vtk_to_numpy(output.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    pairs = vtk_to_numpy(output.GetCellData().GetArray("BoundaryLabels")).reshape(-1, 2).astype(np.int64)
    return points, faces, pairs


def _patient(points, spacing, offset, affine):
    """Scaled crop coordinates to the full grid's voxel indices, then exactly to patient LPS mm."""
    index = points / spacing + offset
    return (index @ affine[:3, :3].T + affine[:3, 3]) * _LPS


def _outward(faces, reverse):
    faces = faces.copy()
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return faces


def _compact(points, faces):
    used, local = np.unique(faces, return_inverse=True)
    return points[used], local.reshape(-1, 3).astype(np.int64)


def _part(structure, points, faces):
    return Part(str(structure["id"]), _name(structure), str(structure.get("color", "#b7c4d0")), int(structure.get("filament", 1)), *_compact(points, faces))


def _name(structure):
    return str(structure.get("name") or structure["id"])


def write(fmt, built, path):
    """Write `built` as one file and return what the job reports. Nothing is published until it is complete."""
    writer = {"3mf": _write_3mf, "stl_zip": _write_stl_zip, "stl": _write_stl_file}.get(fmt)
    if writer is None:
        raise ValueError("The format must be 3mf, stl_zip or stl")
    with atomic_destination(path) as temporary:
        counts = writer(built, temporary)
    parts = [{"id": part.id, "name": part.name, "filament": part.filament, "triangles": count} for part, count in zip(built.parts, counts)]
    return {"bytes": path.stat().st_size, "triangles": sum(counts), "parts": parts}


def _entry(name):
    info = zipfile.ZipInfo(name, _EPOCH)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    return info


def _text(value):
    """XML-safe text: characters XML 1.0 cannot hold become spaces, then markup is escaped for an attribute."""
    value = re.sub(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", " ", value)
    return escape(value, {'"': "&quot;"})


def _write_3mf(built, path):
    """One object of named parts, each a mesh object, placed by one build item; Bambu Studio reads each part's filament."""
    parent = len(built.parts) + 2
    with zipfile.ZipFile(path, "w") as package:
        package.writestr(
            _entry("[Content_Types].xml"),
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Default Extension="config" ContentType="text/xml"/></Types>',
        )
        package.writestr(
            _entry("_rels/.rels"),
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>',
        )
        # ZIP64, as a whole body's model can pass the 2 GiB a plain entry holds. Bambu Studio 2.9.2 reads it.
        with package.open(_entry("3D/3dmodel.model"), "w", force_zip64=True) as model:
            # The application is 3DScan: Bambu Studio 2.9.2 crashed on a file claiming to be its own.
            model.write(
                f'<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" xmlns="{_CORE}">'
                '<metadata name="Application">3DScan</metadata><resources><basematerials id="1">'.encode()
            )
            model.write("".join(f'<base name="{_text(part.name)}" displaycolor="{_color(part.color)}"/>' for part in built.parts).encode())
            model.write(b"</basematerials>")
            for index, part in enumerate(built.parts):
                model.write(f'<object id="{index + 2}" type="model" name="{_text(part.name)}" pid="1" pindex="{index}"><mesh><vertices>'.encode())
                for start in range(0, len(part.points), _CHUNK):
                    rows = part.points[start : start + _CHUNK].tolist()
                    model.write("".join(f'<vertex x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/>' for x, y, z in rows).encode())
                model.write(b"</vertices><triangles>")
                for start in range(0, len(part.faces), _CHUNK):
                    rows = part.faces[start : start + _CHUNK].tolist()
                    model.write("".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in rows).encode())
                model.write(b"</triangles></mesh></object>")
            components = "".join(f'<component objectid="{index + 2}"/>' for index in range(len(built.parts)))
            model.write(f'<object id="{parent}" type="model" name="{_OBJECT}"><components>{components}</components></object>'.encode())
            model.write(f'</resources><build><item objectid="{parent}"/></build></model>'.encode())
        settings = "".join(
            f'<part id="{index + 2}" subtype="normal_part"><metadata key="name" value="{_text(part.name)}"/>'
            f'<metadata key="extruder" value="{part.filament}"/></part>'
            for index, part in enumerate(built.parts)
        )
        package.writestr(
            _entry("Metadata/model_settings.config"),
            f'<?xml version="1.0" encoding="UTF-8"?><config><object id="{parent}"><metadata key="name" value="{_OBJECT}"/>'
            f'<metadata key="extruder" value="1"/>{settings}</object></config>',
        )
    return [len(part.faces) for part in built.parts]


def _color(value):
    return f"{value.upper()}FF" if re.fullmatch(r"#[0-9a-fA-F]{6}", value) else "#B7C4D0FF"


def _write_stl(stream, points, faces, label):
    """Binary STL: an ASCII header naming the surface and frame, then each facet with its unit normal."""
    header = f"3DScan {label} LPS mm".encode("ascii", "replace")[:80]
    stream.write(header.ljust(80, b" "))
    stream.write(struct.pack("<I", len(faces)))
    for start in range(0, len(faces), _CHUNK):
        corners = points[faces[start : start + _CHUNK]]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        records = np.zeros(len(corners), dtype=_STL)
        records["normal"] = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
        records["vertices"] = corners
        stream.write(records.tobytes())


def _write_stl_file(built, path):
    with path.open("wb") as stream:
        _write_stl(stream, *built.shell, "combined")
    return list(built.shell_counts)


def _write_stl_zip(built, path):
    names = _file_names([part.name for part in built.parts])
    with zipfile.ZipFile(path, "w") as package:
        for name, part in zip(names, built.parts):
            with package.open(_entry(name), "w", force_zip64=True) as stream:
                _write_stl(stream, part.points, part.faces, part.name)
    return [len(part.faces) for part in built.parts]


def _file_names(names):
    """Safe, distinct file names in the ZIP, case-insensitively."""
    taken, result = set(), []
    for name in names:
        stem = re.sub(r"[^A-Za-z0-9 ._()-]+", "_", name).strip(" ._")[:100] or "segment"
        candidate, number = stem, 1
        while candidate.lower() in taken:
            number += 1
            candidate = f"{stem} {number}"
        taken.add(candidate.lower())
        result.append(f"{candidate}.stl")
    return result
