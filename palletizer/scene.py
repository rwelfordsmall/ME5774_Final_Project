"""MuJoCo world geometry and scene builder (UR10e arm and top-down gantry)."""

import mujoco
import numpy as np

from pathlib import Path
from .robot import GAP

UR10E = Path(__file__).resolve().parents[1] / "assets" / "universal_robots_ur10e" / "ur10e.xml"
PEDESTAL_H, PEDESTAL_HALF = 0.7, 0.10  # slim 0.20 m pedestal keeps wrist_1 >= 2 cm clear on near deck edge
STATION = np.array([0.0, -0.95, 0.6])
BUFFER_ANGLES = np.radians([0, 180, -45, -135])
BUFFER_R, BUFFER_Z = 0.95, 0.5
ACTIVE = "active"
ACTIVE_PARK = np.array([3.0, -5.0, 0.5])


DECK_Z = 0.144 # euro pallet height (m)
PALLET_SIZE = (1.2, 0.8)
PALLET_CENTER = np.array([0.0, 0.725])
# pallet frame origin is the far-left corner
# pallet x = world +x (right)
# pallet y = world -y (toward robot)
PALLET_ORIGIN = np.array([PALLET_CENTER[0] - 0.6, PALLET_CENTER[1] + 0.4, DECK_Z])
PARK = np.array([4.0, -4.0])

def pallet_to_world(p):
    """Pallet-frame point (x, y, z above deck) -> world."""
    return PALLET_ORIGIN + np.array([p[0], -p[1], p[2]])


def park_pos(k, h):
    """Returns an off stage spot to hide box k when it isn't in the cell"""
    return np.array([PARK[0] + (k % 10) * 0.7, PARK[1] - (k // 10) * 0.7, h / 2 + 0.01])

def _table(spec, name, pos_xy, top_z, half_xy, rgba):
    b = spec.worldbody.add_body(name=name, pos=[pos_xy[0], pos_xy[1], top_z / 2])
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[half_xy[0], half_xy[1], top_z / 2], rgba=rgba)
    return b

def build_gantry(boxes):
    """Minimal MuJoCo world for top-down / gantry visualization (floor, Euro pallet, parked mocap boxes)."""
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    w = spec.worldbody
    w.add_light(pos=[1, -1, 4], dir=[-0.2, 0.2, -1], diffuse=[0.8, 0.8, 0.8],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.55, 0.57, 0.6, 1])
    _table(spec, "pallet", PALLET_CENTER, DECK_Z, [0.6, 0.4], [0.72, 0.55, 0.33, 1])
    rng = np.random.default_rng(0)
    for k, b in enumerate(boxes):
        body = w.add_body(name=f"box{k}", pos=park_pos(k, b.h), mocap=True)
        shade = rng.uniform(0.85, 1.0)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[b.l / 2, b.w / 2, b.h / 2], mass=b.mass,
                      rgba=[0.78 * shade, 0.6 * shade, 0.4 * shade, 1])
    return spec.compile()


def buffer_slot(k):
    """World (x, y, table z) and yaw of buffer slot k."""
    a = BUFFER_ANGLES[k]
    return np.array([BUFFER_R * np.cos(a), BUFFER_R * np.sin(a), BUFFER_Z]), float(a)


def build(boxes):
    """Compile the full UR10e palletizing cell with cameras, scale, mocap boxes, and reusable ACTIVE body."""
    spec = mujoco.MjSpec.from_file(str(UR10E))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.body("base").pos = [0, 0, PEDESTAL_H]
    for name in ["shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3"]:
        spec.body(name + "_link").gravcomp = 1
    for j in spec.joints:
        j.actgravcomp = True
    # visual vacuum gripper in group 2 (ignored by depth cameras)
    tool = spec.body("wrist_3_link")
    tool.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.035, GAP / 2, 0], pos=[0, 0.1 + GAP / 2, 0],
                  quat=[1, 1, 0, 0], rgba=[0.15, 0.15, 0.15, 1], contype=0, conaffinity=0, group=2)
    tool.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.006, 0.04], pos=[0, 0.1 + GAP - 0.006, 0],
                  rgba=[0.9, 0.45, 0.1, 1], contype=0, conaffinity=0, group=2)

    w = spec.worldbody
    w.add_light(pos=[1, -1, 4], dir=[-0.2, 0.2, -1], diffuse=[0.8, 0.8, 0.8],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.55, 0.57, 0.6, 1])
    _table(spec, "pedestal", [0, 0], PEDESTAL_H, [PEDESTAL_HALF, PEDESTAL_HALF], [0.3, 0.3, 0.32, 1])
    _table(spec, "pallet", PALLET_CENTER, DECK_Z, [0.6, 0.4], [0.72, 0.55, 0.33, 1])
    st = _table(spec, "station", STATION[:2], STATION[2], [0.35, 0.35], [0.2, 0.25, 0.3, 1])
    st.add_site(name="scale", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, STATION[2] / 2], size=[0.34, 0.34, 0.01])
    spec.add_sensor(name="scale", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="scale")
    for k in range(len(BUFFER_ANGLES)):
        (x, y, z), a = buffer_slot(k)
        t = _table(spec, f"buffer{k}", [x, y], z, [0.32, 0.25], [0.25, 0.45, 0.3, 1])
        t.quat = [np.cos(a / 2), 0, 0, np.sin(a / 2)]

    w.add_camera(name="pick_cam", pos=[STATION[0], STATION[1], 2.0], orthographic=True, fovy=0.9)
    w.add_camera(name="pallet_cam", pos=[PALLET_CENTER[0], PALLET_CENTER[1], 3.0], orthographic=True, fovy=PALLET_SIZE[1])

    rng = np.random.default_rng(0)
    for k, b in enumerate(boxes):
        body = w.add_body(name=f"box{k}", pos=park_pos(k, b.h), mocap=True)
        shade = rng.uniform(0.85, 1.0)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[b.l / 2, b.w / 2, b.h / 2], mass=b.mass,
                      rgba=[0.78 * shade, 0.6 * shade, 0.4 * shade, 1], friction=[0.8, 0.005, 0.0001])
    body = w.add_body(name=ACTIVE, pos=ACTIVE_PARK)
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05], mass=1.0, friction=[0.8, 0.005, 0.0001])
    for eq, other, on in [("carry", "wrist_3_link", False), ("lock", "world", True)]:
        spec.add_equality(name=eq, type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          name1=ACTIVE, name2=other, active=on, solref=[0.005, 1])
    return spec.compile()


def size_active(m, box, rgba=None):
    """Resize the single reusable ACTIVE dynamic body to match `box` (geometry, mass, inertia)."""
    b, g = m.body(ACTIVE).id, m.body(ACTIVE).geomadr[0]
    half = np.array([box.l, box.w, box.h]) / 2
    m.geom_size[g], m.geom_rbound[g], m.geom_aabb[g] = half, np.linalg.norm(half), [0, 0, 0, *half]
    m.body_mass[b] = box.mass
    m.body_inertia[b] = box.mass / 3 * (half[[1, 0, 0]] ** 2 + half[[2, 2, 1]] ** 2)
    if rgba is not None:
        m.geom_rgba[g] = rgba
    mujoco.mj_setConst(m, mujoco.MjData(m))
