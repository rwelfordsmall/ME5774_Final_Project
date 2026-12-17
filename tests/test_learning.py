import numpy as np, torch
from sb3_contrib import MaskablePPO
from palletizer.rl_env import HM_DIM, N_FEAT, N_OPT, PEEK, CandidateScorerPolicy, PackingEnv, load_policy


def test_transformer_is_permutation_equivariant_and_roundtrips(tmp_path):
    """Shuffling candidate order should shuffle actor logits the same way and leave the critic value unchanged"""
    env = PackingEnv(n_boxes=40, buffer_sizes=(4,), peek=PEEK, arm=False)
    obs, _ = env.reset(seed=1)
    model = MaskablePPO(CandidateScorerPolicy, env, n_steps=32, batch_size=32, n_epochs=2,
                        policy_kwargs=dict(peek=PEEK), seed=0, verbose=0, device="cpu")
    # randomly permute only the valid candidate rows inside the flat observation
    n_valid = int(env.action_masks().sum())
    perm = np.arange(N_OPT)
    perm[:n_valid] = np.random.default_rng(0).permutation(n_valid)
    obs_p = obs.copy()
    s0 = HM_DIM + 3 * PEEK
    obs_p[s0:] = obs[s0:].reshape(N_OPT, N_FEAT)[perm].ravel()
    with torch.no_grad():
        l0, v0 = model.policy.mlp_extractor(torch.as_tensor(obs[None]))
        l1, v1 = model.policy.mlp_extractor(torch.as_tensor(obs_p[None]))
        assert torch.allclose(l1[0, :n_valid], l0[0, perm[:n_valid]], atol=1e-5)
        assert torch.allclose(model.policy.value_net(v1), model.policy.value_net(v0), atol=1e-5)
    model.learn(total_timesteps=64)
    path = tmp_path / "ppo.zip"
    model.save(path)
    assert load_policy(path)(env.pallet, env.cands, env.stream[:PEEK]) is not None


def test_beam_escapes_one_step_dead_end():
    """Depth-2 beam should pass up a larger box that blocks the next conveyor box"""
    from palletizer.boxes import Box
    from palletizer.pallet import Pallet
    from palletizer.rl_env import heuristic_beam_policy
    p = Pallet(size=(0.5, 0.4), max_height=0.2, soft_over=0.0, arm=False)
    big_trap = Box(0, 0.39, 0.29, 0.2, 3.0)  # gives higher 1-step volume reward, but leaves no room for nxt
    fit = Box(1, 0.24, 0.39, 0.2, 2.0)       # smaller on its own, but tiles cleanly alongside nxt
    nxt = Box(2, 0.24, 0.39, 0.2, 2.0)
    assert heuristic_beam_policy(beam=1, depth=1, branch=4)(p, [big_trap, fit], [nxt])[0].id == 0
    assert heuristic_beam_policy(beam=4, depth=2, branch=4)(p, [big_trap, fit], [nxt])[0].id == 1

def test_thermal_warm_start_and_wear_detection():
    import pandas as pd
    from palletizer.maintenance import HealthMonitor, Thermal, run_lifetime
    th = Thermal()
    rises = [th.update(np.full(6, 50.0), 10.0) for _ in range(20)]
    assert np.ptp(rises) < 1e-9  # constant torque -> constant temperature (no cold-start ramp)
    df = pd.concat([run_lifetime(20, 1.0, seed) for seed in range(2)])
    assert (df.collisions == 0).all()
    assert df[df.wear > 0.6].err_rms1.mean() > df[df.wear < 0.2].err_rms1.mean()
    bad, est = HealthMonitor().fit(df, healthy_below=0.4).predict(df)
    assert bad.shape == est.shape == (len(df),)
