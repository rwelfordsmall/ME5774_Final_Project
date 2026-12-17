import math, mujoco, numpy as np, pytest
from palletizer import scene
from palletizer.boxes import Box, generate
from palletizer.cell import flat_policy, greedy_policy, interlock_policy, run_predefined, run_realtime
from palletizer.pallet import Pallet
from palletizer.robot import GAP, HOME, Robot
from palletizer.sim import GantryCell, SimCell


def test_place_poses_clear_the_pedestal():
    m = scene.build([])
    r = Robot(m, mujoco.MjData(m))
    ped = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("pedestal").id]
    arm = [g for g in range(m.ngeom) if r.link_mask[m.geom_bodyid[g]] and m.geom_group[g] == 3]
    fromto = np.zeros(6)
    for x in np.linspace(0.055, 1.145, 7):
        for y in np.linspace(0.055, 0.745, 5):
            w = scene.pallet_to_world([x, y, 0])
            pan = math.atan2(w[1], w[0]) - math.pi
            q = HOME.copy(); q[0] = pan
            for top in (0.8, 0.4, 0.08):
                q = r.ik(w + [0, 0, top + GAP], pan + math.pi / 2, q)
                assert q is not None
                assert min(mujoco.mj_geomDistance(m, r.scratch, a, p, 0.5, fromto) for a in arm for p in ped) >= 0.02


def test_tall_stack_dome_transit_to_buffer_and_back():
    m = scene.build([])
    d = mujoco.MjData(m)
    r = Robot(m, d)
    q_hi = r.ik(np.array([0.216, 0.658, 1.68]), 0.0, HOME.copy())
    assert q_hi is not None
    d.qpos[r.qadr], d.ctrl[:6] = q_hi, q_hi
    mujoco.mj_forward(m, d)
    buf, yaw = scene.buffer_slot(3)
    assert r.move(buf + [0, 0, 0.2 + GAP], yaw, 1.68, z_start=1.68, z_end=1.45)
    assert r.move(scene.pallet_to_world([0.6, 0.4, 1.25]) + [0, 0, GAP], 0.0, 1.85, z_start=1.45, z_end=1.85)


def test_sensing_and_simcell_placement_accuracy():
    truth = [Box(0, 0.39, 0.29, 0.20, 6.0), Box(1, 0.29, 0.19, 0.15, 2.5)]
    with SimCell(truth, rng=0) as cell:
        pal = Pallet(max_height=1.2)
        for b in truth:
            s = cell.arrive()
            assert abs(s.l - b.l) < 0.01 and abs(s.w - b.w) < 0.01 and abs(s.h - b.h) < 0.01
            pl = pal.best(s)
            pal.hmap = cell.place("station", pl)
            pal.placed.append(pl)
        assert np.abs(np.array(cell.place_errors)).max() < 0.01 and cell.robot.collisions == 0


def test_gantry_cell_packs_and_snapshots(tmp_path):
    with GantryCell(generate(25, rng=1)) as cell:
        r = run_realtime(cell, Pallet(max_height=1.2, arm=False, soft_over=0.15), 4, greedy_policy)
        snap = tmp_path / "gantry.png"
        cell.snapshot(snap)
    assert r["n"] >= 15 and snap.exists()


def test_arm_map_blocks_unreachable_far_high_corner():
    from palletizer.pallet import Pallet
    from palletizer.boxes import Box
    p = Pallet(max_height=1.2, soft_over=0.15, arm=True)
    # A tall 0.8 m wall right in front of a low deck spot should block the arm
    p.hmap[:, 40:] = 0.90
    assert p.check(Box(0, 0.29, 0.19, 0.15, 2.0), 50, 10, 0) is None

def test_shake_test_separates_interlocked_block_from_narrow_tower():
    from palletizer.boxes import Box
    from palletizer.pallet import Pallet
    from palletizer.stability import shake_test
    p_wide = Pallet(max_height=1.2, arm=False)
    for k, (i, j, rot) in enumerate([(0, 0, 0), (0, 20, 0), (0, 0, 1), (20, 0, 1)]):
        p_wide.place(p_wide.check(Box(k, 0.39, 0.19, 0.15, 3.0), i, j, rot))
    p_tall = Pallet(max_height=1.2, arm=False)
    for k in range(4):
        p_tall.place(p_tall.check(Box(k, 0.14, 0.09, 0.25, 2.0), 40, 30, 0))
    st_w = shake_test(p_wide.placed, max_g=0.35, duration=2.5, settle=0.4)
    st_t = shake_test(p_tall.placed, max_g=0.35, duration=2.5, settle=0.4)
    assert st_w["fallen"] == 0 and st_t["fallen"] >= 2 and st_w["a_fail_g"] > st_t["a_fail_g"]
