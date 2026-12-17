from palletizer.boxes import corrupt, generate
from palletizer.cell import DryCell, run_predefined
from palletizer.optimizers import plan
from palletizer.pallet import Pallet


def test_interlocked_layers_and_mislabel_recovery():
    boxes = generate(200, rng=0)
    p = Pallet(arm=False)
    pls, _ = plan(p, boxes, "interlock")
    for pl in pls:
        p.place(pl)
    m = p.metrics()
    assert m["util"] > 0.85 and m["bridged"] > 0.70 and m["tower"] < 0.08

    r = run_predefined(DryCell(corrupt(boxes[:40], 0.25, rng=2)), Pallet(arm=False), boxes[:40], "interlock")
    assert r["n"] > 20 and r["rejected"] + r["n"] <= 40


def test_realtime_brick_cuts_towers_vs_flat():
    from palletizer.cell import brick_policy, flat_policy, run_realtime
    boxes = generate(200, rng=3)
    r_flat = run_realtime(DryCell(boxes), Pallet(arm=False, soft_over=0.15), 4, flat_policy)
    r_brick = run_realtime(DryCell(boxes), Pallet(arm=False, soft_over=0.15), 4, brick_policy)
    assert r_flat["rejected"] == 0 and r_brick["rejected"] == 0
    assert r_brick["tower"] < r_flat["tower"] and r_brick["bridged"] > r_flat["bridged"]
