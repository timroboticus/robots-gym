# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.17"]
# ///
"""Puts a robot that others designed, and a policy that others trained for it, on this computer.

    python -m robots_gym.get humanoid [--folder FOLDER]

The humanoid is Berkeley Humanoid Lite: its body is licensed under CC-BY-SA-4.0 and its policy under
MIT, unlike this package. `CREDITS.txt` in the folder says so; keep it with the files.
"""

import argparse
import hashlib
import importlib.util
import os
import re
import shutil
import struct
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "robots"
GITHUB = "https://raw.githubusercontent.com/HybridRobotics"
BODY = (
    f"{GITHUB}/berkeley-humanoid-lite-assets/fc90fedd008b1e56a22e3c5221548d6b24f49707"
    "/data/robots/berkeley_humanoid/berkeley_humanoid_lite"
)
POLICY = (
    f"{GITHUB}/berkeley-humanoid-lite/984741a3623c93b0583ccfdc479f1f8b1c4d900e"
    "/checkpoints/policy_humanoid.onnx"
)
SHA256 = "4a97c2b595206795e3bc65ea710716626bcc42acdec9ea881df18d0b3139cf30"
"""Of all downloads, one after another."""
HIPS_M = 0.55
"""The design has its origin on the ground. Ours is this much higher, inside the body."""
DETAIL_M = 0.0015
CREDITS = """\
Berkeley Humanoid Lite, by The Berkeley Humanoid Lite Project Developers.

body.ron and meshes/: CC-BY-SA-4.0, https://creativecommons.org/licenses/by-sa/4.0/
  from https://github.com/HybridRobotics/berkeley-humanoid-lite-assets
  Changed: converted to other file formats and axes, with simplified meshes.
policy.bin: MIT, Copyright (c) 2025, The Berkeley Humanoid Lite Project Developers
  from https://github.com/HybridRobotics/berkeley-humanoid-lite
  Changed: converted to another file format.
"""


def download() -> dict[str, bytes]:
    def fetch(url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()

    files = {"body": fetch(f"{BODY}/mjcf/berkeley_humanoid_lite.xml"), "policy": fetch(POLICY)}
    names = sorted(set(re.findall(r'mesh="(\w+)"', files["body"].decode())))
    with ThreadPoolExecutor(8) as pool:
        meshes = pool.map(lambda name: fetch(f"{BODY}/meshes/{name}.stl"), names)
        files |= dict(zip(names, meshes, strict=True))
    found = hashlib.sha256(b"".join(files.values())).hexdigest()
    if found != SHA256:
        raise RuntimeError(f"the downloads are not the files that were checked: SHA-256 {found}")
    return files


def numbers(text: str) -> list[float]:
    return [float(v) for v in text.split()]


def row(values) -> str:
    return "(" + ", ".join(f"{v:.9g}" for v in values) + ")"


def axes(v) -> tuple[float, ...]:
    """MuJoCo's x ahead, y left, z up to our x right, y up, z back."""
    return (-v[1] + 0.0, v[2] + 0.0, -v[0] + 0.0)


def pose(element: ET.Element) -> str:
    w, *xyz = numbers(element.get("quat", "1 0 0 0"))
    position = axes(numbers(element.get("pos", "0 0 0")))
    return f"position_m: {row(position)}, rotation: {row((*axes(xyz), w))}"


def inertia(text: str) -> tuple[float, ...]:
    """From xx, yy, zz, xy, xz, yz, in the same order."""
    xx, yy, zz, xy, xz, yz = numbers(text)
    return (yy, zz, xx, -yz, xy, -xz)


def shape(geom: ET.Element) -> str:
    size = numbers(geom.get("size", ""))
    if geom.get("type") == "box":
        x, y, z = size
        kind = f"Box({row((2 * y, 2 * z, 2 * x))})"
    elif geom.get("type") == "cylinder":
        kind = f"Cylinder(radius_m: {size[0]:.9g}, length_m: {2 * size[1]:.9g})"
    else:
        raise ValueError(f"unexpected shape {geom.get('type')}")
    return f"({pose(geom)}, shape: {kind})"


def body_ron(body: ET.Element, friction: str, indent: str = "") -> str:
    inner = indent + "    "
    lines = [f'name: "{body.get("name")}"', pose(body)]
    joint = body.find("joint")
    if joint is not None:
        low_high = row(numbers(joint.get("range", "")))
        axis = row(axes(numbers(joint.get("axis", ""))))
        lines.append(
            f'joint: (name: "{joint.get("name")}", axis: {axis}, limits_rad: {low_high}, '
            f"frictionloss_nm: {friction})"
        )
    mass = body.find("inertial")
    if mass is not None:
        lines.append(
            f"inertial: (mass_kg: {mass.get('mass')}, "
            f"center_m: {row(axes(numbers(mass.get('pos', ''))))}, "
            f"inertia_kg_m2: {row(inertia(mass.get('fullinertia', '')))})"
        )
    solid = [shape(g) for g in body.findall("geom") if g.get("class") == "collision"]
    looks = [f'({pose(g)}, mesh: "{g.get("mesh")}")' for g in body.findall("geom") if g.get("mesh")]
    for name, parts in (("shapes", solid), ("looks", looks)):
        if parts:
            lines.append(f"{name}: [{', '.join(parts)}]")
    children = [body_ron(child, friction, inner + "    ") for child in body.findall("body")]
    if children:
        nested = "".join(f"{inner}    {child},\n" for child in children)
        lines.append(f"children: [\n{nested}{inner}]")
    return "(\n" + "".join(f"{inner}{line},\n" for line in lines) + f"{indent})"


def convert_body(text: str) -> str:
    root = ET.fromstring(text)
    body = root.find("worldbody/body")
    joint = root.find("default/default/joint")
    assert body is not None and joint is not None
    for part in body:
        if part.tag in ("body", "geom", "inertial"):
            x, y, z = numbers(part.get("pos", "0 0 0"))
            part.set("pos", f"{x} {y} {z - HIPS_M}")
    return body_ron(body, joint.get("frictionloss", "0")) + "\n"


def convert_mesh(stl: bytes) -> bytes:
    """Corner positions and triangles, with corners that are close together merged."""
    import numpy as np

    count = struct.unpack_from("<I", stl, 80)[0]
    facets = np.frombuffer(stl, np.dtype([("f", "<f4", 12), ("_", "<u2")]), count, 84)["f"]
    x, y, z = facets[:, 3:].reshape(-1, 3).T
    corners = np.column_stack([-y, z, -x])
    cells = np.round(corners / DETAIL_M).astype(np.int64)
    _, first, index = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    triangles = index.reshape(-1, 3)
    a, b, c = triangles.T
    triangles = triangles[(a != b) & (b != c) & (a != c)]
    head = struct.pack("<II", len(first), len(triangles))
    return head + corners[first].astype("<f4").tobytes() + triangles.astype("<u4").tobytes()


def convert_policy(onnx_file: bytes) -> bytes:
    """Layers of weights and biases. Between them is ELU, the only thing this network has."""
    import onnx  # pyright: ignore[reportMissingImports]
    from onnx import numpy_helper  # pyright: ignore[reportMissingImports]

    graph = onnx.load_from_string(onnx_file).graph
    if [node.op_type for node in graph.node] != ["Gemm", "Elu"] * 3 + ["Gemm"]:
        raise ValueError("unexpected kind of network")
    arrays = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    layers = [node.input[1:] for node in graph.node if node.op_type == "Gemm"]
    out = struct.pack("<I", len(layers))
    for weight, bias in layers:
        out += struct.pack("<II", *arrays[weight].shape)
        out += arrays[weight].astype("<f4").tobytes() + arrays[bias].astype("<f4").tobytes()
    return out


def get_humanoid(folder: Path) -> Path:
    if (folder / "CREDITS.txt").exists():
        return folder
    files = download()
    (folder / "meshes").mkdir(parents=True, exist_ok=True)
    (folder / "body.ron").write_text(convert_body(files.pop("body").decode()))
    (folder / "policy.bin").write_bytes(convert_policy(files.pop("policy")))
    for name, stl in files.items():
        (folder / "meshes" / f"{name}.mesh").write_bytes(convert_mesh(stl))
    # Last: it says that the rest is complete.
    (folder / "CREDITS.txt").write_text(CREDITS)
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=["humanoid"])
    parser.add_argument("--folder", type=Path, default=None)
    args = parser.parse_args()
    folder = (args.folder or CACHE / args.robot).resolve()
    if importlib.util.find_spec("onnx") is None:
        uv = shutil.which("uv")
        if uv is None:
            raise SystemExit("needs uv (https://docs.astral.sh/uv), or the Python package onnx")
        run = [uv, "run", "--script", __file__, args.robot, "--folder", str(folder)]
        raise SystemExit(subprocess.run(run).returncode)
    print(get_humanoid(folder))


if __name__ == "__main__":
    main()
