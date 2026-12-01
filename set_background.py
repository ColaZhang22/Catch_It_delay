"""Swap the background scenery in the DCMM scene XMLs.

The object is thrown at the robot from +y, so everything here lives behind the
thrower and is seen by the head camera (and only by it -- the wrist camera never
looks that way).

Rules every style follows:

* visual only -- ``contype=0 conaffinity=0 mass=0`` via the ``bg`` default class,
  so nothing collides and nothing enters the mass matrix;
* nothing closer than ~5 m in y. The head camera reaches y=1.72 while the robot
  chases the object, and DcmmVecEnv.preprocess_depth_with_mask keeps only pixels
  closer than 3 m, so the scenery must stay beyond that;
* nothing saturated red, and nothing that renders near-black. The same mask keeps
  pixels with R>=5, G<=15, B<=15, which near-black pixels satisfy -- shadowed dark
  scenery leaks into the object mask. Textured materials therefore carry
  ``emission``, and flat colours stay bright enough to clear the threshold.
  ``--check`` verifies this.

Usage:
    python set_background.py wall
    python set_background.py warehouse --check
    python set_background.py street
    python set_background.py none          # back to the original empty scene
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import xml.etree.ElementTree as _ET

SCENES = [
    "assets/urdf/x1_xarm6_leap_right_object.xml",
    "assets/urdf/x1_xarm6_leap_right_unseen_object.xml",
]

# The compiler derives znear/zfar from the model extent, so a big backdrop would
# silently rescale the depth image. Pin it to the value of the original scene.
STATISTIC = {
    SCENES[0]: '<statistic extent="2.6641728080349036" center="0 0.14387459 0.3320864"/>',
    SCENES[1]: '<statistic extent="2.6641728080349036" center="0 0.14990995 0.3320864"/>',
}

DEFAULT_BLOCK = """    <default>
        <!-- background scenery: rendered only, never collides and carries no mass -->
        <default class="bg">
            <geom contype="0" conaffinity="0" group="0" mass="0"/>
        </default>
    </default>
"""

# --------------------------------------------------------------------------- #
# style: wall -- a plain concrete wall behind the thrower
# --------------------------------------------------------------------------- #

WALL_ASSETS = """        <texture type="2d" name="tex-backwall" file="assets/textures/gray-plaster.png"/>
        <material name="backwall" texture="tex-backwall" texuniform="true" texrepeat="1 1" reflectance="0.0" specular="0.1" shininess="0.1"/>
"""

WALL_BODY = """        <body name="background" pos="0 0 0" childclass="bg">
            <!-- a plane, not a box: a thin box smears its texture along the thin axis -->
            <geom name="back_wall" type="plane" pos="0 6 2" size="12 2 0.05" euler="1.5708 0 0"
                  material="backwall"/>
        </body>
"""

# --------------------------------------------------------------------------- #
# style: warehouse -- shelving, crates, a work table, drums
# --------------------------------------------------------------------------- #

WAREHOUSE_ASSETS = WALL_ASSETS + """        <texture type="2d" name="tex-bg-crate" file="assets/textures/gray-woodgrain.png"/>
        <material name="bg-crate" texture="tex-bg-crate" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.0"/>
        <texture type="2d" name="tex-bg-blue" file="assets/textures/blue-wood.png"/>
        <material name="bg-blue" texture="tex-bg-blue" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.0"/>
        <texture type="2d" name="tex-bg-green" file="assets/textures/green-wood.png"/>
        <material name="bg-green" texture="tex-bg-green" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.0"/>
        <texture type="2d" name="tex-bg-metal" file="assets/textures/steel-brushed.png"/>
        <material name="bg-metal" texture="tex-bg-metal" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.15"/>
        <texture type="2d" name="tex-bg-ply" file="assets/textures/wood-tiles.png"/>
        <material name="bg-ply" texture="tex-bg-ply" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.0"/>
"""

WAREHOUSE_BODY = """        <body name="background" pos="0 0.50 0" childclass="bg">
            <geom name="back_wall" type="plane" pos="0 6.50 2" size="12 2 0.05" euler="1.5708 0 0"
                  material="backwall"/>

            <!-- shelving rack, left -->
            <geom name="bg_rack_post_a" type="box" pos="-3.06 6.00 1.07" size="0.035 0.035 1.07" material="bg-metal"/>
            <geom name="bg_rack_post_b" type="box" pos="-1.54 6.00 1.07" size="0.035 0.035 1.07" material="bg-metal"/>
            <geom name="bg_rack_post_c" type="box" pos="-3.06 6.40 1.07" size="0.035 0.035 1.07" material="bg-metal"/>
            <geom name="bg_rack_post_d" type="box" pos="-1.54 6.40 1.07" size="0.035 0.035 1.07" material="bg-metal"/>
            <geom name="bg_shelf_0" type="box" pos="-2.30 6.20 0.42" size="0.80 0.25 0.02" rgba="0.72 0.70 0.66 1"/>
            <geom name="bg_shelf_1" type="box" pos="-2.30 6.20 0.92" size="0.80 0.25 0.02" rgba="0.72 0.70 0.66 1"/>
            <geom name="bg_shelf_2" type="box" pos="-2.30 6.20 1.42" size="0.80 0.25 0.02" rgba="0.72 0.70 0.66 1"/>
            <geom name="bg_shelf_3" type="box" pos="-2.30 6.20 1.92" size="0.80 0.25 0.02" rgba="0.72 0.70 0.66 1"/>
            <!-- shelf contents -->
            <geom name="bg_item_00" type="box" pos="-2.85 6.18 0.60" size="0.14 0.14 0.16" material="bg-crate"/>
            <geom name="bg_item_01" type="box" pos="-2.48 6.22 0.57" size="0.11 0.12 0.13" euler="0 0 0.18" material="bg-blue"/>
            <geom name="bg_item_02" type="cylinder" pos="-2.10 6.16 0.58" size="0.09 0.14" material="bg-metal"/>
            <geom name="bg_item_03" type="box" pos="-1.78 6.20 0.56" size="0.09 0.10 0.12" material="bg-green"/>
            <geom name="bg_item_10" type="box" pos="-2.78 6.20 1.12" size="0.16 0.15 0.18" material="bg-green"/>
            <geom name="bg_item_11" type="box" pos="-2.38 6.18 1.09" size="0.12 0.13 0.15" euler="0 0 -0.22" material="bg-crate"/>
            <geom name="bg_item_12" type="cylinder" pos="-1.95 6.22 1.07" size="0.08 0.13" material="bg-blue"/>
            <geom name="bg_item_20" type="cylinder" pos="-2.90 6.20 1.60" size="0.10 0.16" material="bg-metal"/>
            <geom name="bg_item_21" type="box" pos="-2.45 6.20 1.64" size="0.18 0.15 0.20" material="bg-blue"/>
            <geom name="bg_item_22" type="box" pos="-1.92 6.18 1.56" size="0.10 0.11 0.12" material="bg-crate"/>
            <geom name="bg_item_30" type="box" pos="-2.70 6.20 2.12" size="0.20 0.17 0.18" material="bg-crate"/>
            <geom name="bg_item_31" type="box" pos="-2.10 6.20 2.08" size="0.16 0.14 0.14" material="bg-green"/>

            <!-- crate stack, centre-left -->
            <geom name="bg_crate_a" type="box" pos="-0.85 6.05 0.28" size="0.28 0.28 0.28" material="bg-crate"/>
            <geom name="bg_crate_b" type="box" pos="-0.80 6.08 0.78" size="0.22 0.22 0.22" euler="0 0 0.26" material="bg-blue"/>
            <geom name="bg_crate_c" type="box" pos="-0.22 6.22 0.18" size="0.30 0.24 0.18" euler="0 0 -0.12" material="bg-green"/>
            <geom name="bg_pallet"  type="box" pos="-1.45 5.75 0.05" size="0.50 0.35 0.05" material="bg-ply"/>

            <!-- work table, centre-right -->
            <geom name="bg_table_top" type="box" pos="1.25 6.10 0.74" size="0.75 0.28 0.03" material="bg-ply"/>
            <geom name="bg_table_leg_a" type="box" pos="0.56 5.88 0.37" size="0.035 0.035 0.37" material="bg-metal"/>
            <geom name="bg_table_leg_b" type="box" pos="1.94 5.88 0.37" size="0.035 0.035 0.37" material="bg-metal"/>
            <geom name="bg_table_leg_c" type="box" pos="0.56 6.32 0.37" size="0.035 0.035 0.37" material="bg-metal"/>
            <geom name="bg_table_leg_d" type="box" pos="1.94 6.32 0.37" size="0.035 0.035 0.37" material="bg-metal"/>
            <geom name="bg_table_box"  type="box" pos="0.78 6.12 0.89" size="0.14 0.12 0.12" material="bg-crate"/>
            <geom name="bg_table_can"  type="cylinder" pos="1.14 6.05 0.86" size="0.055 0.09" material="bg-metal"/>
            <geom name="bg_table_jar"  type="cylinder" pos="1.36 6.16 0.84" size="0.07 0.07" material="bg-blue"/>
            <geom name="bg_table_ball" type="sphere" pos="1.62 6.06 0.85" size="0.08" rgba="0.85 0.83 0.78 1"/>
            <geom name="bg_table_tray" type="box" pos="1.82 6.14 0.80" size="0.16 0.12 0.03" material="bg-green"/>

            <!-- drums, right -->
            <geom name="bg_drum_a" type="cylinder" pos="2.55 6.02 0.42" size="0.26 0.42" material="bg-metal"/>
            <geom name="bg_drum_b" type="cylinder" pos="3.08 6.24 0.42" size="0.26 0.42" material="bg-blue"/>
            <geom name="bg_drum_lid" type="cylinder" pos="2.55 6.02 0.86" size="0.27 0.02" rgba="0.35 0.37 0.40 1"/>
            <geom name="bg_cabinet" type="box" pos="3.30 6.12 0.80" size="0.34 0.30 0.80" material="bg-metal"/>

            <!-- things hanging on the wall -->
            <geom name="bg_board"  type="box" pos="0.30 6.46 1.62" size="0.55 0.02 0.38" rgba="0.93 0.93 0.90 1"/>
            <geom name="bg_poster" type="box" pos="2.15 6.46 1.70" size="0.28 0.02 0.40" rgba="0.33 0.44 0.58 1"/>
            <geom name="bg_panel"  type="box" pos="-0.90 6.46 1.48" size="0.20 0.02 0.26" rgba="0.58 0.58 0.54 1"/>
            <geom name="bg_pipe_a" type="cylinder" pos="0.00 6.38 2.22" size="0.055 2.80" euler="0 1.5708 0" rgba="0.62 0.63 0.65 1"/>
            <geom name="bg_pipe_b" type="cylinder" pos="0.00 6.30 2.04" size="0.035 2.80" euler="0 1.5708 0" rgba="0.45 0.50 0.55 1"/>
        </body>
"""

# --------------------------------------------------------------------------- #
# style: street -- pavement, parked car, lamp post, tree, building facade
# --------------------------------------------------------------------------- #

STREET_ASSETS = """        <texture type="2d" name="tex-bg-brick" file="assets/textures/white-bricks.png"/>
        <material name="bg-brick" texture="tex-bg-brick" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.0"/>
        <texture type="2d" name="tex-bg-paving" file="assets/textures/light-gray-floor-tile.png"/>
        <material name="bg-paving" texture="tex-bg-paving" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.0"/>
        <texture type="2d" name="tex-bg-metal" file="assets/textures/steel-brushed.png"/>
        <material name="bg-metal" texture="tex-bg-metal" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.15"/>
        <texture type="2d" name="tex-bg-plank" file="assets/textures/light-wood.png"/>
        <material name="bg-plank" texture="tex-bg-plank" texuniform="true" texrepeat="1 1" emission="0.2" reflectance="0.0"/>
        <!-- flat colours carry emission too: in shadow they would otherwise render
             near-black, which the red object mask accepts -->
        <material name="bg-road"  rgba="0.40 0.40 0.42 1" emission="0.25"/>
        <material name="bg-kerb"  rgba="0.74 0.73 0.70 1" emission="0.15"/>
        <material name="bg-paint" rgba="0.90 0.90 0.86 1" emission="0.15"/>
        <material name="bg-car"   rgba="0.36 0.46 0.60 1" emission="0.22"/>
        <material name="bg-glass" rgba="0.42 0.52 0.60 1" emission="0.25"/>
        <material name="bg-tyre"  rgba="0.34 0.34 0.36 1" emission="0.30"/>
        <material name="bg-leaf"  rgba="0.33 0.49 0.29 1" emission="0.22"/>
        <material name="bg-bark"  rgba="0.42 0.34 0.26 1" emission="0.20"/>
        <material name="bg-sign"  rgba="0.22 0.38 0.64 1" emission="0.22"/>
"""

STREET_BODY = """        <body name="background" pos="0 0 0" childclass="bg">
            <!-- Everything here is tall and sits as close as the 3 m depth gate allows
                 (nearest scenery y=5.05, i.e. 3.33 m from the head camera at its furthest
                 reach). Flat-on-the-ground detail such as road markings is wasted at this
                 camera's 21 degree downward pitch, where it compresses to a few pixels, so
                 the street is carried by the shopfront, the parked car and the lamp post. -->
            <geom name="bg_kerb"     type="box" pos="0 5.65 0.07" size="14 0.08 0.07" material="bg-kerb"/>
            <geom name="bg_road"     type="box" pos="0 7.00 0.012" size="14 1.35 0.012" material="bg-road"/>
            <geom name="bg_kerb_far" type="box" pos="0 8.40 0.07" size="14 0.08 0.07" material="bg-kerb"/>

            <!-- shopfront across the road -->
            <geom name="bg_facade" type="plane" pos="0 8.60 2.4" size="14 2.4 0.05" euler="1.5708 0 0" material="bg-brick"/>
            <geom name="bg_win_a" type="box" pos="-3.30 8.55 1.50" size="0.80 0.04 0.80" material="bg-glass"/>
            <geom name="bg_win_b" type="box" pos="-1.45 8.55 1.50" size="0.80 0.04 0.80" material="bg-glass"/>
            <geom name="bg_win_c" type="box" pos="1.55 8.55 1.50" size="0.80 0.04 0.80" material="bg-glass"/>
            <geom name="bg_win_d" type="box" pos="3.40 8.55 1.50" size="0.80 0.04 0.80" material="bg-glass"/>
            <geom name="bg_door"       type="box" pos="0.05 8.55 1.05" size="0.55 0.04 1.05" material="bg-plank"/>
            <geom name="bg_door_glass" type="box" pos="0.05 8.51 1.30" size="0.40 0.02 0.60" material="bg-glass"/>
            <geom name="bg_awning"  type="box" pos="0.05 8.32 2.50" size="1.40 0.30 0.05" material="bg-sign"/>
            <geom name="bg_sign_a"  type="box" pos="-2.40 8.55 2.95" size="1.60 0.04 0.32" material="bg-sign"/>
            <geom name="bg_sign_b"  type="box" pos="2.50 8.55 2.95" size="1.20 0.04 0.32" material="bg-leaf"/>
            <geom name="bg_pilaster_a" type="box" pos="-2.35 8.52 1.60" size="0.14 0.06 1.60" material="bg-kerb"/>
            <geom name="bg_pilaster_b" type="box" pos="2.50 8.52 1.60" size="0.14 0.06 1.60" material="bg-kerb"/>

            <!-- car parked at the kerb, on the road behind the pavement furniture -->
            <geom name="bg_car_skirt" type="box" pos="0.60 7.20 0.36" size="2.05 0.82 0.10" material="bg-car"/>
            <geom name="bg_car_body"  type="box" pos="0.60 7.20 0.65" size="2.15 0.88 0.35" material="bg-car"/>
            <geom name="bg_car_cabin" type="box" pos="0.30 7.20 1.26" size="1.05 0.80 0.28" material="bg-car"/>
            <geom name="bg_car_roof"  type="box" pos="0.30 7.20 1.55" size="1.00 0.76 0.03" material="bg-kerb"/>
            <geom name="bg_car_wind_f" type="box" pos="-0.70 7.20 1.24" size="0.06 0.74 0.24" euler="0 0.35 0" material="bg-glass"/>
            <geom name="bg_car_wind_s" type="box" pos="0.30 6.34 1.26" size="0.95 0.02 0.20" material="bg-glass"/>
            <geom name="bg_car_wh_a" type="cylinder" pos="-0.85 6.42 0.33" size="0.33 0.11" euler="1.5708 0 0" material="bg-tyre"/>
            <geom name="bg_car_wh_b" type="cylinder" pos="2.00 6.42 0.33" size="0.33 0.11" euler="1.5708 0 0" material="bg-tyre"/>
            <geom name="bg_car_wh_c" type="cylinder" pos="-0.85 7.98 0.33" size="0.33 0.11" euler="1.5708 0 0" material="bg-tyre"/>
            <geom name="bg_car_wh_d" type="cylinder" pos="2.00 7.98 0.33" size="0.33 0.11" euler="1.5708 0 0" material="bg-tyre"/>

            <!-- street furniture, spread along the near pavement so nothing overlaps -->
            <geom name="bg_tree_trunk"  type="cylinder" pos="-3.85 5.25 1.10" size="0.15 1.10" material="bg-bark"/>
            <geom name="bg_tree_leaf_a" type="sphere" pos="-3.85 5.25 2.55" size="0.75" material="bg-leaf"/>
            <geom name="bg_tree_leaf_b" type="sphere" pos="-3.35 5.55 2.90" size="0.52" material="bg-leaf"/>
            <geom name="bg_lamp_base" type="cylinder" pos="-2.30 5.20 0.12" size="0.13 0.12" material="bg-metal"/>
            <geom name="bg_lamp_post" type="cylinder" pos="-2.30 5.20 1.60" size="0.07 1.60" material="bg-metal"/>
            <geom name="bg_lamp_arm"  type="cylinder" pos="-2.05 5.20 3.14" size="0.05 0.27" euler="0 1.5708 0" material="bg-metal"/>
            <geom name="bg_lamp_head" type="box" pos="-1.78 5.20 3.07" size="0.20 0.10 0.07" material="bg-paint"/>
            <geom name="bg_bin"     type="cylinder" pos="1.70 5.22 0.42" size="0.23 0.42" material="bg-metal"/>
            <geom name="bg_bin_lid" type="cylinder" pos="1.70 5.22 0.87" size="0.25 0.03" material="bg-leaf"/>
            <geom name="bg_sign_post"  type="cylinder" pos="3.30 5.20 1.15" size="0.04 1.15" material="bg-metal"/>
            <geom name="bg_sign_plate" type="box" pos="3.30 5.17 2.15" size="0.34 0.02 0.26" material="bg-sign"/>
        </body>
"""

# --------------------------------------------------------------------------- #
# moving actors: real robots from MuJoCo Menagerie, imported by
# tools/import_robot.py into assets/robots/*.xml as jointless mocap bodies and
# posed every step by background_actors.py
# --------------------------------------------------------------------------- #

ROBOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "robots")

# actor -> (fragment, x it patrols around). The x spans are kept disjoint so two
# robots never drive through each other; see background_actors.PATHS.
ACTOR_FRAGMENTS = (
    ("go2", -2.30),         # Unitree Go2 quadruped   -> act_dog (+ 4 swinging legs)
    ("tiago", 0.40),        # PAL TIAGo mobile base   -> act_amr
    ("stretch", 2.70),      # Hello Robot Stretch 3   -> act_cart
)


def _fragment(key: str):
    path = os.path.join(ROBOT_DIR, f"{key}.xml")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run tools/import_robot.py {key} "
                         f"--menagerie /path/to/mujoco_menagerie")
    return _ET.parse(path).getroot()


def actor_assets() -> str:
    out = []
    for key, _ in ACTOR_FRAGMENTS:
        for elem in _fragment(key).find("asset"):
            out.append("        " + _ET.tostring(elem, encoding="unicode").strip())
    return "\n".join(out) + "\n"


def actors(lane_y: float) -> str:
    """Place the imported robots on their lane.

    A fragment declares each body at its offset from the robot's ground anchor,
    so placing one is just a translation in x and y.
    """
    out = ["        <!-- background robots: Menagerie models as mocap bodies,\n"
           "             moved every step by background_actors.py -->\n"]
    for key, x in ACTOR_FRAGMENTS:
        for body in _fragment(key).find("bodies"):
            ox, oy, oz = (float(v) for v in body.get("pos").split())
            body.set("pos", f"{x + ox:.5g} {lane_y + oy:.5g} {oz:.5g}")
            out.append("        " + _ET.tostring(body, encoding="unicode").strip() + "\n")
    return "".join(out)


STYLES = {
    "none": ("", "", None),
    "wall": (WALL_ASSETS, WALL_BODY, 5.30),
    "warehouse": (WAREHOUSE_ASSETS, WAREHOUSE_BODY, 5.30),
    "street": (STREET_ASSETS, STREET_BODY, 5.40),
}

# Anchors delimiting the region this script owns. The ground material sits inside
# it, so a style can repave the floor as well as fill the background.
WOODPLANE = '        <texture file="assets/textures/light-wood.png" name="woodplane" type="2d"/>\n'
GROUND_WOOD = ('        <material name="groundplane" texture="woodplane" texuniform="true"'
               ' texrepeat="5 5" reflectance="0.2"/>\n')
GROUND_PAVING = ('        <texture type="2d" name="tex-paving" file="assets/textures/light-gray-floor-tile.png"/>\n'
                 '        <material name="groundplane" texture="tex-paving" texuniform="true"'
                 ' texrepeat="5 5" reflectance="0.05"/>\n')
FLOOR_GEOM = '        <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>\n'
HEADER = "        <!-- background scenery, written by set_background.py (style: %s) -->\n"


def _replace_region(text: str, start_after: str, stop_before: str, new: str) -> str:
    """Replace everything between an anchor line and the next marker line."""
    i = text.index(start_after, 0) + len(start_after)
    j = text.index(stop_before, i)
    return text[:i] + new + text[j:]


def _validate(path: str) -> None:
    """Parse the scene both ways the project does.

    MuJoCo's parser is the lenient one: it accepts things ElementTree rejects, such
    as '--' inside an XML comment. DcmmVecEnv._reset_object() goes through
    ElementTree on every env construction, so a scene that only satisfies MuJoCo
    blows up at env creation with a confusing from_xml_string(None).
    """
    import xml.etree.ElementTree as ET

    ET.parse(path)
    import mujoco

    mujoco.MjModel.from_xml_string(open(path).read())


def apply_style(style: str) -> None:
    assets, body, lane_y = STYLES[style]
    if lane_y is not None:
        assets += actor_assets()
        body += actors(lane_y)
    for path in SCENES:
        s = open(path).read()

        # one-off scaffolding, kept by every style
        if "<default>" not in s:
            s = s.replace("    <worldbody>", DEFAULT_BLOCK + "    <worldbody>", 1)
        if "<statistic" not in s:
            s = s.replace("    <worldbody>", "    " + STATISTIC[path] + "\n    <worldbody>", 1)
        # the glass texture is declared as a second skybox in the stock scene, which
        # fights the gradient skybox on the line above it
        s = s.replace('<texture type="skybox" file="assets/textures/glass.png" name="tex-glass"/>',
                      '<texture type="2d" file="assets/textures/glass.png" name="tex-glass"/>')

        ground = GROUND_PAVING if style == "street" else GROUND_WOOD
        s = _replace_region(s, WOODPLANE, "        <!-- object-bottle -->",
                            ground + ((HEADER % style) + assets if assets else ""))
        s = _replace_region(s, FLOOR_GEOM, '        <body name="base_link"', body)
        open(path, "w").write(s)
        _validate(path)
        print(f"  {path}: background -> {style}")


def check(style: str) -> int:
    """Render the head camera and make sure only the object survives the red mask."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2 as cv
    import mujoco
    import numpy as np

    bad = 0
    for path in SCENES:
        m = mujoco.MjModel.from_xml_string(open(path).read())
        d = mujoco.MjData(m)
        jid = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "object")]
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object")
        # The actors move, so one pose proves nothing: sweep a full lap of the
        # slowest path and check the mask at each sample.
        import background_actors

        times = np.linspace(0.0, max(p[2] for p in background_actors.PATHS.values()), 12)
        poses = ([0, 2.3, 1.3], [0.4, 1.8, 1.5], [-0.3, 2.5, 1.0],
                 [0.2, 2.0, 0.9], [-0.4, 2.4, 1.6])
        stray = ball = margin = 10**6
        stray = ball = 0
        margin = 255
        for k, t in enumerate(times):
            p = poses[k % len(poses)]
            d.qpos[jid:jid + 3] = p
            background_actors.step(m, d, t=float(t))
            mujoco.mj_forward(m, d)
            with mujoco.Renderer(m, 112, 112) as r:
                r.update_scene(d, camera="top")
                rgb = r.render()
            with mujoco.Renderer(m, 112, 112) as r:
                r.enable_segmentation_rendering()
                r.update_scene(d, camera="top")
                seg = r.render()
            red = cv.inRange(rgb, np.array([5, 0, 0]), np.array([255, 15, 15])) > 0
            ids = seg[..., 0][red]
            stray += int((ids != gid).sum())
            ball += int((ids == gid).sum())
            # how close the scenery comes to the mask's G,B <= 15 bound
            back = (seg[..., 0] != gid) & (rgb[..., 0] >= 5)
            if back.any():
                margin = min(margin, int(np.max(rgb[back][:, 1:], axis=1).min()))
        status = "ok" if stray == 0 else "FAIL"
        note = "" if ball else "  (this scene's object geom is a mesh, never red)"
        print(f"  {path}: stray red px={stray} ball px={ball} "
              f"over {len(times)} times x poses, darkest scenery max(G,B)={margin} "
              f"vs bound 15  [{status}]{note}")
        bad += stray
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("style", choices=sorted(STYLES))
    parser.add_argument("--check", action="store_true",
                        help="render the head camera and verify the object mask stays clean")
    args = parser.parse_args()

    print(f"applying background style '{args.style}'")
    apply_style(args.style)
    if args.check:
        print("checking the object mask")
        if check(args.style):
            print("background leaks into the object mask", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
