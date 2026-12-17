"""Standalone MuJoCo dynamic shake-test stability validator.

Takes a finished Pallet layout, spawns every placed box as a dynamic free body on an X/Y-actuated
Euro pallet deck (cardboard friction ~0.50, noslip solver), lets the stack settle under gravity,
and ramps a smooth circular horizontal shake from 0 -> max_g.
"""
import math
import time

import mujoco
import numpy as np

from . import scene

G = 9.81


def _build_shake_model(placed, friction=0.50):
    """Compile a dynamic MuJoCo world with an X/Y slide-actuated Euro pallet and free-body boxes."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.iterations = 50
    spec.option.noslip_iterations = 3
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720

    w = spec.worldbody
    w.add_light(pos=[1.5, -1.5, 4.0], dir=[-0.25, 0.25, -1.0], diffuse=[0.85, 0.85, 0.85],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
               rgba=[0.52, 0.55, 0.58, 1], friction=[friction, 0.005, 0.0001])

    # Euro pallet deck mounted on orthogonal X/Y slide joints for smooth 360-deg orbital shaking
    deck = w.add_body(name="pallet_deck", pos=[scene.PALLET_CENTER[0], scene.PALLET_CENTER[1], scene.DECK_Z / 2])
    deck.add_joint(name="shake_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], range=[-0.3, 0.3])
    deck.add_joint(name="shake_y", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], range=[-0.3, 0.3])
    deck.add_geom(name="pallet_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[scene.PALLET_SIZE[0] / 2, scene.PALLET_SIZE[1] / 2, scene.DECK_Z / 2],
                  mass=200.0, rgba=[0.72, 0.55, 0.33, 1], friction=[friction, 0.005, 0.0001],
                  solref=[0.008, 1.0])
    for ax in ("x", "y"):
        act = spec.add_actuator(name=f"act_{ax}", target=f"shake_{ax}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        # stiff PD position servo: F = 6e5 * (ctrl - q) - 2.5e4 * qvel
        act.gainprm[0] = 6e5
        act.biasprm[:3] = [0.0, -6e5, -2.5e4]

    rng = np.random.default_rng(0)
    for k, pl in enumerate(placed):
        b = pl.box
        cx = (pl.i + pl.nx / 2) * 0.01
        cy = (pl.j + pl.ny / 2) * 0.01
        pos = scene.pallet_to_world([cx, cy, pl.z + b.h / 2])
        yaw = math.pi / 2 * pl.rot
        body = w.add_body(name=f"sbox{k}", pos=pos, quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        body.add_freejoint()
        shade = rng.uniform(0.84, 1.0)
        body.add_geom(name=f"sbox_g{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[b.l / 2, b.w / 2, b.h / 2], mass=b.mass,
                      rgba=[0.78 * shade, 0.60 * shade, 0.40 * shade, 1],
                      friction=[friction, 0.005, 0.0001], solref=[0.008, 1.0])
    return spec.compile()


def shake_test(placed, max_g=0.50, duration=5.0, freq=1.5, settle=0.8, friction=0.50,
               viewer=False, speed=1.0, snapshot=None):
    """Run gravity settle + circular lateral acceleration ramp (0 -> max_g) on `placed` boxes.
    Returns dict(n, static_fallen, a_fail_g, a_10pct_g, fallen, fallen_pct, max_tilt_deg)."""
    n = len(placed)
    if n == 0:
        return dict(n=0, static_fallen=0, a_fail_g=max_g, a_10pct_g=max_g,
                    fallen=0, fallen_pct=0.0, max_tilt_deg=0.0)

    m = _build_shake_model(placed, friction=friction)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    deck_id = m.body("pallet_deck").id
    box_ids = np.array([m.body(f"sbox{k}").id for k in range(n)])
    geom_ids = np.array([m.geom(f"sbox_g{k}").id for k in range(n)])
    init_rel = d.xpos[box_ids] - d.xpos[deck_id]

    vw = None
    if viewer:
        from mujoco import viewer as mj_viewer
        vw = mj_viewer.launch_passive(m, d)
        vw.cam.lookat[:] = [*scene.PALLET_CENTER, 0.7]
        vw.cam.distance, vw.cam.elevation, vw.cam.azimuth = 3.2, -22, 130

    dt = m.opt.timestep
    omega = 2.0 * math.pi * freq
    a_max = max_g * G / (omega ** 2)
    wall0 = time.perf_counter()
    last_sync = 0.0

    def _step_and_sync():
        nonlocal last_sync
        mujoco.mj_step(m, d)
        if vw and vw.is_running() and d.time - last_sync >= speed / 60.0:
            vw.sync()
            last_sync = d.time
            rem = d.time / speed - (time.perf_counter() - wall0)
            if rem > 0:
                time.sleep(min(rem, 0.05))

    def _check_failures(ref_rel):
        rel = d.xpos[box_ids] - d.xpos[deck_id]
        # Tilt angle of each box's local z-axis from vertical (world +z)
        cos_t = np.clip(d.xmat[box_ids, 8], -1.0, 1.0)
        tilt = np.degrees(np.arccos(cos_t))
        dropped = (ref_rel[:, 2] - rel[:, 2]) > 0.08
        slid = np.hypot(rel[:, 0] - ref_rel[:, 0], rel[:, 1] - ref_rel[:, 1]) > 0.10
        failed = (tilt > 25.0) | dropped | slid
        return failed, float(tilt.max())

    # Phase 1: static gravity settle (0 g)
    for _ in range(int(settle / dt)):
        d.ctrl[:2] = 0.0
        _step_and_sync()
    static_fail, max_tilt = _check_failures(init_rel)
    static_fallen = int(static_fail.sum())
    ever_failed = static_fail.copy()
    highlight = bool(viewer or snapshot)
    if highlight:
        for k in np.flatnonzero(ever_failed):
            m.geom_rgba[geom_ids[k]] = [0.85, 0.20, 0.20, 1.0]

    # Reference settled pose for boxes that survived static gravity
    settled_rel = d.xpos[box_ids] - d.xpos[deck_id]
    a_fail_g = 0.0 if static_fallen > 0 else max_g
    thresh_10 = max(1, int(math.ceil(0.10 * n)))
    a_10pct_g = 0.0 if static_fallen >= thresh_10 else max_g

    # Phase 2: smooth circular lateral shake ramping 0 -> max_g
    shake_steps = int(duration / dt)
    check_every = max(1, int(0.05 / dt))
    for s in range(1, shake_steps + 1):
        t = s * dt
        ramp = min(t / 0.4, 1.0) * (t / duration)  # jerk-free start, linear ramp to max_g
        amp = a_max * ramp
        d.ctrl[0] = amp * math.sin(omega * t)
        d.ctrl[1] = amp * (1.0 - math.cos(omega * t))
        _step_and_sync()
        if s % check_every == 0 or s == shake_steps:
            failed, tilt = _check_failures(settled_rel)
            max_tilt = max(max_tilt, tilt)
            cur_g = max_g * ramp
            newly = failed & ~ever_failed
            if newly.any():
                ever_failed |= newly
                if highlight:
                    for k in np.flatnonzero(newly):
                        m.geom_rgba[geom_ids[k]] = [0.85, 0.20, 0.20, 1.0]
                if a_fail_g == max_g:
                    a_fail_g = cur_g
                if a_10pct_g == max_g and int(ever_failed.sum()) >= thresh_10:
                    a_10pct_g = cur_g

    if snapshot:
        r = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [*scene.PALLET_CENTER, 0.7]
        cam.distance, cam.elevation, cam.azimuth = 3.2, -22, 130
        r.update_scene(d, cam)
        import cv2
        cv2.imwrite(str(snapshot), cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        r.close()

    if vw:
        print("close the shake-test viewer window to exit")
        while vw.is_running():
            vw.sync()
            time.sleep(0.05)
        vw.close()

    fallen = int(ever_failed.sum())
    return dict(
        n=n, static_fallen=static_fallen,
        a_fail_g=round(a_fail_g, 3), a_10pct_g=round(a_10pct_g, 3),
        fallen=fallen, fallen_pct=round(100.0 * fallen / n, 1),
        max_tilt_deg=round(max_tilt, 1),
    )