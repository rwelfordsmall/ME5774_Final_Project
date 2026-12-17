from palletizer.boxes import Box, CATALOG_FOOTPRINTS, HELD_OUT_IDX, generate, load_csv, save_csv
from palletizer.cell import DryCell, greedy_policy, run_realtime
from palletizer.pallet import Pallet


def test_catalog_and_csv_roundtrip(tmp_path):
    train = generate(100, rng=0, held_out=False)
    ood = generate(50, rng=1, held_out=True)
    p = Pallet(arm=False)
    held_cells = {(round(CATALOG_FOOTPRINTS[k, 0] * 100), round(CATALOG_FOOTPRINTS[k, 1] * 100)) for k in HELD_OUT_IDX}
    assert all(p.footprint(b, 0) not in held_cells for b in train)
    assert all(p.footprint(b, 0) in held_cells for b in ood)
    csv_path = tmp_path / "m.csv"
    save_csv(train[:5], csv_path)
    assert load_csv(csv_path) == train[:5]


def test_support_overhang_rejected_and_dry_realtime_packs():
    p = Pallet(size=(0.8, 0.4), max_height=0.6, arm=False)
    p.place(p.check(Box(0, 0.19, 0.19, 0.2, 2.0), 0, 0, 0))
    assert p.check(Box(1, 0.39, 0.19, 0.2, 2.0), 0, 0, 0) is None  # only 50% supported

    r = run_realtime(DryCell(generate(200, rng=0)), Pallet(max_height=1.2, soft_over=0.15, arm=False), 4, greedy_policy)
    assert r["n"] >= 50 and r["util"] > 0.50 and r["rejected"] == 0
