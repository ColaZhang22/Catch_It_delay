"""Turn a MuJoCo Menagerie robot into background scenery for the DCMM scene.

The Menagerie models are full robots: joints, actuators, sensors, collision
geometry. None of that can go into this scene -- extra joints would shift the
absolute qpos indices DcmmVecEnv reads (``qpos[15:21]``, ``qpos[21:37]``) and
extra actuators would change ``model.nu``, which the env sizes ``ctrl`` from. So
this keeps only what is drawn:

* every ``<default>`` class is resolved and folded into the geoms that use it,
  so no class names travel into the scene and nothing has to be kept in sync;
* only visual geoms survive (Menagerie puts them in group 2, collision in 3);
* each kept geom is baked into world coordinates relative to its actor root, so
  the whole kinematic chain collapses to one rigid, jointless body;
* a robot may be split into several roots ("limbs"), which is how a quadruped
  keeps swinging legs: each leg becomes its own mocap body that
  background_actors.py rotates about its hip.

Meshes and materials are copied and renamed with the robot's prefix so two
robots can never collide over a name.

    python tools/import_robot.py --list
    python tools/import_robot.py go2
    python tools/import_robot.py --all
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH_OUT = os.path.join(ROOT, "assets", "meshes")
FRAGMENT_OUT = os.path.join(ROOT, "assets", "robots")

# actor name -> how to carve the Menagerie model up
ROBOTS = {
    "go2": dict(
        source="unitree_go2/go2.xml",
        actor="act_dog",
        root="base",
        # detached so they can swing; order must match background_actors.LEG_PHASE
        limbs=("FL_hip", "FR_hip", "RL_hip", "RR_hip"),
    ),
    "tiago": dict(
        source="pal_tiago/tiago.xml",
        visual_group="1",          # this model draws group 1 and collides in group 0
        actor="act_amr",
        root=None,          # whole robot, one rigid body
        limbs=(),
    ),
    "stretch": dict(
        source="hello_robot_stretch_3/stretch.xml",
        actor="act_cart",
        root=None,
        limbs=(),
    ),
}

VISUAL_GROUP = "2"      # usual Menagerie convention: 2 = visual, 3 = collision

# The object mask in DcmmVecEnv.preprocess_depth_with_mask keeps pixels with
# R>=5, G<=15, B<=15. Under this scene's white light a grey surface renders at
# roughly 155*value, so anything below ~0.1 lands inside that band and leaks into
# the mask as if it were the red object -- which is what the robots' black
# plastics do. Emission cannot fix it, because emission scales the base colour:
# no amount of it lifts 0.037 past 15. So every channel gets a floor instead,
# which also rules out a saturated red part (G,B low) passing for the object.
# 0.18 was not enough: in the deepest shade it renders at exactly 15, and the
# mask's bound is inclusive. 0.3 clears it by roughly 2x.
MIN_CHANNEL = 0.30


def _lift(rgba: str) -> str:
    v = _nums(rgba)
    v[:3] = np.maximum(v[:3], MIN_CHANNEL)
    return " ".join(f"{c:.4g}" for c in v)


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #

def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _quat_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _nums(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.replace(",", " ").split()])


def _local(elem: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """The (pos, quat) an element declares, in its parent's frame."""
    pos = _nums(elem.get("pos", "0 0 0"))
    if elem.get("quat") is not None:
        q = _nums(elem.get("quat"))
    elif elem.get("euler") is not None:
        r, p, y = _nums(elem.get("euler"))          # compiler is angle="radian"
        q = _quat_mul(_quat_mul(
            np.array([math.cos(y / 2), 0, 0, math.sin(y / 2)]),
            np.array([math.cos(p / 2), 0, math.sin(p / 2), 0])),
            np.array([math.cos(r / 2), math.sin(r / 2), 0, 0]))
    elif elem.get("axisangle") is not None:
        v = _nums(elem.get("axisangle"))
        axis, ang = v[:3], v[3]
        axis = axis / (np.linalg.norm(axis) or 1.0)
        q = np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * axis])
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0])
    return pos, q / (np.linalg.norm(q) or 1.0)


def _compose(parent: tuple[np.ndarray, np.ndarray],
             child: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pp, pq = parent
    cp, cq = child
    return pp + _quat_mat(pq) @ cp, _quat_mul(pq, cq)


# --------------------------------------------------------------------------- #
# defaults
# --------------------------------------------------------------------------- #

def resolve_defaults(root: ET.Element) -> dict[str, dict]:
    """class name -> merged attributes for a <geom> in that class."""
    out: dict[str, dict] = {}

    def walk(node: ET.Element, inherited: dict, name: str | None):
        attrs = dict(inherited)
        geom = node.find("geom")
        if geom is not None:
            attrs.update(geom.attrib)
        # the unnamed top-level <default> is the implicit base for every geom
        out[name or ""] = attrs
        for child in node.findall("default"):
            walk(child, attrs, child.get("class"))

    for top in root.findall("default"):
        walk(top, {}, top.get("class"))
    return out


def geom_attrs(geom: ET.Element, classes: dict[str, dict], inherited_class: str | None) -> dict:
    cls = geom.get("class") or inherited_class
    attrs = dict(classes.get(cls) or classes.get("", {}))
    attrs.update(geom.attrib)
    attrs.pop("class", None)
    return attrs


# --------------------------------------------------------------------------- #
# import
# --------------------------------------------------------------------------- #

class Importer:
    def __init__(self, menagerie: str, key: str, spec: dict):
        self.key = key
        self.spec = spec
        self.src = os.path.join(menagerie, spec["source"])
        self.tree = ET.parse(self.src)
        self.root = self.tree.getroot()
        self.classes = resolve_defaults(self.root)
        self.srcdir = os.path.dirname(self.src)
        compiler = self.root.find("compiler")
        # assetdir is the fallback for meshdir/texturedir when they are not given
        assetdir = compiler.get("assetdir") if compiler is not None else None
        meshdir = (compiler.get("meshdir") if compiler is not None else None) or assetdir or "."
        self.meshdir = os.path.normpath(os.path.join(self.srcdir, meshdir))
        self.used_meshes: set[str] = set()
        self.used_materials: set[str] = set()

    # -- naming ------------------------------------------------------------ #
    def p(self, name: str) -> str:
        return f"{self.key}_{name}"

    # -- geometry ---------------------------------------------------------- #
    def _collect(self, body: ET.Element, frame, inherited_class, stop: set[str], out: list):
        cls = body.get("childclass") or inherited_class
        for geom in body.findall("geom"):
            attrs = geom_attrs(geom, self.classes, cls)
            if attrs.get("group") != self.spec.get("visual_group", VISUAL_GROUP):
                continue
            gpos, gquat = _compose(frame, _local(geom))
            keep = {k: v for k, v in attrs.items()
                    if k not in ("pos", "quat", "euler", "axisangle", "group",
                                 "contype", "conaffinity", "mass", "density",
                                 "friction", "margin", "condim", "priority",
                                 "solimp", "solref", "name")}
            if "mesh" in keep:
                self.used_meshes.add(keep["mesh"])
                keep["mesh"] = self.p(keep["mesh"])
            if "rgba" in keep:
                keep["rgba"] = _lift(keep["rgba"])
            if "material" in keep:
                self.used_materials.add(keep["material"])
                keep["material"] = self.p(keep["material"])
            keep["pos"] = " ".join(f"{v:.5g}" for v in gpos)
            keep["quat"] = " ".join(f"{v:.6g}" for v in gquat)
            out.append(keep)
        for child in body.findall("body"):
            if child.get("name") in stop:
                continue
            self._collect(child, _compose(frame, _local(child)), cls, stop, out)

    def _find_body(self, name: str | None) -> ET.Element:
        world = self.root.find("worldbody")
        if name is None:
            bodies = world.findall("body")
            if len(bodies) != 1:
                raise SystemExit(f"{self.key}: expected one root body, found {len(bodies)}")
            return bodies[0]
        for b in world.iter("body"):
            if b.get("name") == name:
                return b
        raise SystemExit(f"{self.key}: no body named {name!r}")

    def build_bodies(self) -> list[tuple[str, np.ndarray, list]]:
        """[(body name, offset from the actor's ground anchor, [geom attrs])]"""
        root_body = self._find_body(self.spec["root"])
        limbs = set(self.spec["limbs"])
        root_pos, root_quat = _local(root_body)
        if abs(np.linalg.norm(root_quat - np.array([1.0, 0, 0, 0]))) > 1e-9:
            raise SystemExit(f"{self.key}: rotated root body is not supported")

        out = []
        geoms: list = []
        # the root keeps its declared height: that is the robot's standing pose
        self._collect(root_body, (np.zeros(3), np.array([1.0, 0, 0, 0])),
                      root_body.get("childclass"), limbs, geoms)
        out.append((self.spec["actor"], np.array([0.0, 0.0, root_pos[2]]), geoms))

        for i, limb in enumerate(self.spec["limbs"]):
            body = self._find_body(limb)
            lpos, lquat = _local(body)
            geoms = []
            self._collect(body, (np.zeros(3), lquat), body.get("childclass"), set(), geoms)
            out.append((f"{self.spec['actor']}_leg{i}",
                        np.array([lpos[0], lpos[1], root_pos[2] + lpos[2]]), geoms))
        return out

    # -- assets ------------------------------------------------------------ #
    def build_assets(self) -> list[str]:
        asset = self.root.find("asset")
        lines, textures = [], {}
        out_dir = os.path.join(MESH_OUT, self.key)
        os.makedirs(out_dir, exist_ok=True)

        for mesh in asset.findall("mesh"):
            name = mesh.get("name") or os.path.splitext(os.path.basename(mesh.get("file")))[0]
            if name not in self.used_meshes:
                continue
            rel = mesh.get("file")
            dst = os.path.join(out_dir, os.path.basename(rel))
            shutil.copyfile(os.path.join(self.meshdir, rel), dst)
            attrs = dict(mesh.attrib)
            attrs["name"] = self.p(name)
            attrs["file"] = f"{self.key}/{os.path.basename(rel)}"
            # these meshes only ever back massless visual geoms, but the compiler
            # still computes their inertia and rejects thin shells outright
            attrs["inertia"] = "shell"
            lines.append("        <mesh " +
                         " ".join(f'{k}="{v}"' for k, v in attrs.items()) + "/>")

        for mat in asset.findall("material"):
            name = mat.get("name")
            if name not in self.used_materials:
                continue
            attrs = dict(mat.attrib)
            attrs["name"] = self.p(name)
            if "texture" in attrs:
                textures[attrs["texture"]] = True
                attrs["texture"] = self.p(attrs["texture"])
            attrs["rgba"] = _lift(attrs.get("rgba", "1 1 1 1"))
            attrs.setdefault("emission", "0.2")
            lines.append("        <material " +
                         " ".join(f'{k}="{v}"' for k, v in attrs.items()) + "/>")

        for tex in asset.findall("texture"):
            # like meshes, an unnamed texture takes its name from the file
            name = tex.get("name") or os.path.splitext(os.path.basename(tex.get("file", "")))[0]
            if name not in textures:
                continue
            attrs = dict(tex.attrib)
            attrs["name"] = self.p(name)
            if "file" in attrs:
                dst = os.path.join(out_dir, os.path.basename(attrs["file"]))
                shutil.copyfile(os.path.join(self.meshdir, attrs["file"]), dst)
                # textures resolve against texturedir, which the scene leaves unset,
                # so they are written relative to the working directory the way the
                # scene's own textures are; meshes go through meshdir instead
                attrs["file"] = ("assets/meshes/%s/%s"
                                 % (self.key, os.path.basename(attrs["file"])))
            lines.insert(0, "        <texture " +
                         " ".join(f'{k}="{v}"' for k, v in attrs.items()) + "/>")
        return lines

    # -- output ------------------------------------------------------------ #
    def run(self) -> str:
        bodies = self.build_bodies()
        assets = self.build_assets()          # after build_bodies: it fills used_*

        out = ['<robot name="%s" source="%s">' % (self.key, self.spec["source"]),
               "    <asset>", *assets, "    </asset>", "    <bodies>"]
        for name, offset, geoms in bodies:
            out.append('        <body name="%s" mocap="true" pos="%s">'
                       % (name, " ".join(f"{v:.5g}" for v in offset)))
            for g in geoms:
                out.append("            <geom " +
                           " ".join(f'{k}="{v}"' for k, v in sorted(g.items())) +
                           ' contype="0" conaffinity="0" mass="0" group="0"/>')
            out.append("        </body>")
        out += ["    </bodies>", "</robot>", ""]

        os.makedirs(FRAGMENT_OUT, exist_ok=True)
        path = os.path.join(FRAGMENT_OUT, f"{self.key}.xml")
        open(path, "w").write("\n".join(out))
        ngeom = sum(len(g) for _, _, g in bodies)
        print(f"{self.key}: {len(bodies)} mocap bodies, {ngeom} visual geoms, "
              f"{len(self.used_meshes)} meshes -> {os.path.relpath(path, ROOT)}")
        return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("robots", nargs="*", choices=sorted(ROBOTS) + [[]], default=[])
    ap.add_argument("--menagerie", required=False,
                    default=os.environ.get("MENAGERIE", ""),
                    help="path to a mujoco_menagerie checkout")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k, v in ROBOTS.items():
            print(f"{k:10s} {v['source']:36s} -> {v['actor']}")
        return 0
    if not args.menagerie:
        print("need --menagerie /path/to/mujoco_menagerie", file=sys.stderr)
        return 2

    keys = sorted(ROBOTS) if args.all else args.robots
    if not keys:
        print("nothing to do; pass robot names or --all", file=sys.stderr)
        return 2
    for key in keys:
        Importer(args.menagerie, key, ROBOTS[key]).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
