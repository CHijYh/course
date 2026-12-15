"""Экспорт цветной сцены в Wavefront OBJ и glTF 2.0 (GLB)."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .contours import top_faces
from .project import ProjectError
from .viewer import SCENE_COLORS


def _parts(scene):
    terrain = scene.terrain
    top = top_faces(terrain)
    uv = terrain.vertices[:, :2] / scene.dimensions
    yield "terrain", terrain.vertices, uv, [("surface", terrain.faces[top]), ("base", terrain.faces[~top])]
    for kind, mesh in scene.objects:
        yield mesh.name, mesh.vertices, None, [(kind, mesh.faces)]


def _linear_color(hex_color):
    srgb = np.array(list(bytes.fromhex(hex_color[1:]))) / 255
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).tolist()


def _asset(folder, data, extension):
    # Имена по содержимому позволяют нескольким OBJ безопасно использовать одну папку.
    path = folder / f"kosmoscreen_{sha256(data).hexdigest()[:20]}.{extension}"
    path.write_bytes(data)
    return path.name


def _write_obj(scene, path, png):
    texture = _asset(path.parent, png, "png")
    materials = [f"newmtl surface\nKd 1 1 1\nmap_Kd {texture}\n"]
    for name, color in SCENE_COLORS.items():
        kd = " ".join(f"{v:.6f}" for v in _linear_color(color))
        materials.append(f"newmtl {name}\nKd {kd}\n")
    library = _asset(path.parent, "\n".join(materials).encode("ascii"), "mtl")
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(f"# Kosmoscreen | millimetres | Z up\nmtllib {library}\n")
        offset = 1  # OBJ нумерует вершины от единицы, сквозным образом для всех объектов.
        for name, vertices, uv, sections in _parts(scene):
            name = "_".join(name.split()).replace("#", "_").replace(chr(92), "_")
            out.write(f"o {name}\n")
            np.savetxt(out, vertices, fmt="v %.12g %.12g %.12g")
            if uv is not None:
                np.savetxt(out, uv, fmt="vt %.9g %.9g")
            for material, faces in sections:
                out.write(f"usemtl {material}\n")
                if material == "surface":
                    # Рельеф идёт первым, поэтому индексы v и vt совпадают.
                    out.writelines(f"f {a}/{a} {b}/{b} {c}/{c}\n" for a, b, c in faces + offset)
                else:
                    np.savetxt(out, faces + offset, fmt="f %d %d %d")
            offset += len(vertices)
    return [texture, library]


def _write_glb(scene, path, png):
    binary = bytearray()
    views, accessors, meshes, nodes = [], [], [], []

    def buffer_view(data, **fields):
        binary.extend(bytes(-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), **fields})
        binary.extend(data)
        return len(views) - 1

    def accessor(array, kind, *, position=False):
        indices = kind == "SCALAR"
        data = np.asarray(array, dtype="<u4" if indices else "<f4")
        view = buffer_view(data.tobytes(), target=34963 if indices else 34962)
        item = {"bufferView": view, "componentType": 5125 if indices else 5126,
                "count": data.size if indices else len(data), "type": kind}
        if position:
            item.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        accessors.append(item)
        return len(accessors) - 1

    materials = []
    for name in ("surface", *SCENE_COLORS):
        pbr = {"metallicFactor": 0, "roughnessFactor": 1}
        if name == "surface":
            pbr["baseColorTexture"] = {"index": 0}
        else:
            pbr["baseColorFactor"] = [*_linear_color(SCENE_COLORS[name]), 1]
        materials.append({"name": name, "pbrMetallicRoughness": pbr})
    material_ids = {material["name"]: i for i, material in enumerate(materials)}

    for name, vertices, uv, sections in _parts(scene):
        # glTF использует метры и ось Y вверх. Поворот (x, z, -y) сохраняет обход граней.
        positions = vertices[:, [0, 2, 1]] * [0.001, 0.001, -0.001]
        points = accessor(positions, "VEC3", position=True)
        if uv is not None:
            uv[:, 1] = 1 - uv[:, 1]  # В glTF начало текстуры в левом верхнем углу.
            texcoords = accessor(uv, "VEC2")
        primitives = []
        for material, faces in sections:
            attributes = {"POSITION": points}
            if material == "surface":
                attributes["TEXCOORD_0"] = texcoords
            primitives.append({"attributes": attributes, "indices": accessor(faces, "SCALAR"),
                               "material": material_ids[material]})
        nodes.append({"name": name, "mesh": len(meshes)})
        meshes.append({"name": name, "primitives": primitives})

    image_view = buffer_view(png)
    document = {"asset": {"version": "2.0", "generator": "Kosmoscreen"},
                "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
                "nodes": nodes, "meshes": meshes, "materials": materials,
                "textures": [{"source": 0, "sampler": 0}], "samplers": [{"wrapS": 33071, "wrapT": 33071}],
                "images": [{"bufferView": image_view, "mimeType": "image/png"}],
                "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    header = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    binary.extend(bytes(-len(binary) % 4))
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary)))
        out.write(struct.pack("<I4s", len(header), b"JSON"))
        out.write(header)
        out.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        out.write(binary)


def export_scene(scene, destination):
    path = Path(destination)
    extension = path.suffix.lower()
    if extension not in (".obj", ".glb"):
        raise ProjectError("Выберите расширение .obj или .glb.")
    image = BytesIO()
    Image.fromarray(scene.texture).save(image, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        if extension == ".obj":
            for asset in _write_obj(scene, staged, image.getvalue()):
                (staged.parent / asset).replace(path.parent / asset)
        else:
            _write_glb(scene, staged, image.getvalue())
        staged.replace(path)
    return path
