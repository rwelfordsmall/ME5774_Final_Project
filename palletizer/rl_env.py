"""RL packing policy for real-time conveyor mode (Transformer MaskablePPO scoring up to 64 candidate spots)"""
from dataclasses import replace
from functools import partial

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from . import reach
from .boxes import generate
from .cell import brick_key
from .pallet import Z_TOL, Pallet

# action cap, 5 cm heightmap pooling factor, 2 heightmap channels (max and mean), and 3-box conveyor lookahead
N_OPT, POOL, HM_CH, PEEK = 64, 5, 2, 3
HM_NX, HM_NY = round(1.2 / 0.01) // POOL, round(0.8 / 0.01) // POOL  # 24 x 16 pooled grid
HM_DIM = HM_CH * HM_NX * HM_NY
DEFAULT_HEIGHT, DEFAULT_SOFT_OVER = 1.2, 0.15

FEATURE_NAMES = [
    "dx", "dy", "h", "cx", "cy", "z", "top", "volume", "flush",
    "bridged", "bridge_share", "unbridged", "spire_h", "trapped",
    "above_neighbors", "above_mean", "wall_contact", "dead_sliver",
    "plateau_area", "arm_shadow", "overheight",
]
N_FEAT = len(FEATURE_NAMES)

# default reward weights (multipliers on box volume plus direct penalties for waste and reach blocking)
W_BRIDGE, W_SPIRE, W_TRAP, W_ROUGH = 0.55, 0.45, 0.50, 0.10
W_SLIVER, W_EDGE, W_PLATEAU, W_SHADOW, W_OVER = 0.08, 0.25, 0.25, 0.03, 1.80


def _interleave_by_box(band, limit):
    """Keep slot 0 as the top-ranked move, then round-robin across boxes so one box doesn't hog all candidate slots"""
    if len(band) <= limit:
        return band
    out = [band[0]]
    groups = {}
    for o in band[1:]:
        groups.setdefault(o[0].id, []).append(o)
    queues = list(groups.values())
    idx = 0
    while len(out) < limit and queues:
        q = queues[idx % len(queues)]
        out.append(q.pop(0))
        if not q:
            queues.pop(idx % len(queues))
        else:
            idx += 1
    return out


def candidates(pallet, boxes, right_align=True):
    """Build up to N_OPT feasible (box, placement) options from the lowest 3 height bands"""
    seen, opts = set(), []
    for b in boxes:
        # skip duplicate box dimensions in the buffer/station so we don't waste action slots on identical options
        key = (b.l, b.w, b.h)
        if key in seen:
            continue
        seen.add(key)
        opts += [(b, replace(pl, box=b)) for pl in pallet.options(b, brick=True, right_align=right_align)]
    if not opts:
        return []
    # peel off the lowest 3 height bands (each within Z_TOL of its floor) and sort each band with brick_key
    rem, bands = opts, []
    while rem and len(bands) < 3:
        z0 = min(pl.z for _, pl in rem)
        band = sorted((o for o in rem if o[1].z <= z0 + Z_TOL), key=lambda o: brick_key(pallet, o, z0))
        bands.append(band)
        rem = [o for o in rem if o[1].z > z0 + Z_TOL]
    if len(bands) == 1:
        return _interleave_by_box(bands[0], N_OPT)
    # split the 64 slots across the 3 bands (36 lowest, 18 middle, 10 upper)
    quotas = [36, 18, 10][:len(bands)]
    taken = [_interleave_by_box(b, q) for b, q in zip(bands, quotas)]
    picked_ids = {id(o) for chunk in taken for o in chunk}
    out = [o for chunk in taken for o in chunk]
    # if any band came up short of its quota, backfill leftover slots from the others
    if len(out) < N_OPT:
        for b in bands:
            for o in b:
                if id(o) not in picked_ids:
                    out.append(o)
                    if len(out) >= N_OPT:
                        return out[:N_OPT]
    return out[:N_OPT]


def stacking(pallet, pl):
    """Compute structural support stats for pl before placing it: bridged flag, bridge_share, unbridged flag, spire height, and trapped air (m^3)"""
    shares = pallet.support_shares(pl)
    bridged = int(len(shares) >= 2)
    # fraction of footprint resting on boxes other than the single main support box
    bridge_share = float(sum(s for _, s in shares[1:])) if bridged else 0.0
    # ignore boxes sitting on the pallet deck (z <= 1 cm) when flagging unbridged single-box stacks
    unbridged = int(pl.z > 0.01 and len(shares) == 1)
    spire_h = pallet.spire_height(pl) if unbridged else 0.0
    # volume of empty air sealed underneath the box footprint
    cells = pallet.hmap[pl.i:pl.i + pl.nx, pl.j:pl.j + pl.ny]
    trapped = float(np.clip(pl.z - cells, 0, None).sum()) * pallet.res**2
    return bridged, bridge_share, unbridged, spire_h, trapped


def candidate_features(pallet, box, pl, hmap_mean=None):
    """Compute the 21 normalized geometric and structural features for one candidate placement"""
    dx, dy, h = pl.dims
    c = pallet.center(pl)
    L, W = pallet.size
    H = pallet.max_height
    if hmap_mean is None:
        hmap_mean = float(pallet.hmap.mean())
    bridged, bridge_share, unbridged, spire_h, trapped = stacking(pallet, pl)
    footprint_vol = pl.nx * pl.ny * pallet.res**2 * H
    top = pl.z + h
    # height of this box's top relative to adjacent boxes and the whole pallet mean
    above_nb = float(np.clip((top - pallet.border_mean(pl)) / H, -1.0, 1.0))
    above_mean = float(np.clip((top - hmap_mean) / H, -1.0, 1.0))
    wall = pallet.wall_contact(pl)
    sliver = pallet.dead_sliver(pl)
    plateau = pallet.plateau_area(pl)
    # arm shadow only matters when the UR10e reach constraint is active (0 in gantry mode)
    shadow = reach.arm_shadow(pallet.hmap, pl) if pallet.arm else 0.0
    over = max(top - H, 0.0) / max(pallet.soft_over, DEFAULT_SOFT_OVER)
    # divide dimensions and volume by rough upper bounds so every feature lands near [0, 1] or [-1, 1]
    return [
        dx / 0.6, dy / 0.6, h / 0.4, c[0] / L, c[1] / W, pl.z / H, top / H,
        box.volume / 0.05, pallet.flush(pl), bridged, bridge_share, unbridged,
        spire_h / H, trapped / footprint_vol, above_nb, above_mean,
        wall, sliver, plateau, shadow, over,
    ]


def roughness(pallet):
    """Heightmap standard deviation normalized by max_height (lower means a flatter top surface)"""
    return float(pallet.hmap.std()) / pallet.max_height


def placement_reward(pallet, box, pl, w_bridge=W_BRIDGE, w_spire=W_SPIRE, w_trap=W_TRAP, w_rough=W_ROUGH,
                     w_sliver=W_SLIVER, w_edge=W_EDGE, w_plateau=W_PLATEAU, w_shadow=W_SHADOW, w_over=W_OVER):
    """Per-step reward: box volume fraction scaled by structural quality, minus direct waste and height penalties"""
    H = pallet.max_height
    V = pallet.size[0] * pallet.size[1] * H
    dv = box.volume / V
    bridged, bridge_share, unbridged, spire_h, trapped = stacking(pallet, pl)
    # scale the volume reward up for bridging and down for tall single-box spires
    mult = (1.0
            + w_bridge * (0.5 * bridged + 0.5 * bridge_share)
            - w_spire * unbridged * (0.5 + 0.5 * spire_h / H))
    if w_edge:
        # favor packing against pallet walls on lower layers, tapering to 0 near the top
        mult += w_edge * pallet.wall_contact(pl) * max(1.0 - pl.z / H, 0.0)
    if w_plateau:
        mult += w_plateau * pallet.plateau_area(pl)
    over = max(pl.z + pl.box.h - H, 0.0)
    if w_over and over > 0:
        # penalize boxes poking into the soft overheight band above max_height
        mult -= w_over * (over / max(pallet.soft_over, DEFAULT_SOFT_OVER))
    # subtract trapped air, narrow slivers, and arm-blocking walls directly
    r = dv * mult - w_trap * trapped / V
    if w_sliver:
        r -= w_sliver * pallet.dead_sliver(pl)
    if w_shadow and pallet.arm:
        r -= w_shadow * reach.arm_shadow(pallet.hmap, pl)
    if w_rough:
        # reward moves that flatten the top surface and penalize moves that make it choppier
        r_before = roughness(pallet)
        hm_after = pallet.hmap.copy()
        hm_after[pl.i:pl.i + pl.nx, pl.j:pl.j + pl.ny] = pl.z + pl.box.h
        r_after = float(hm_after.std()) / H
        r += w_rough * (r_before - r_after)
    return float(r)


def encode(pallet, boxes, upcoming=(), peek=PEEK, right_align=True):
    """Pack the current state into (candidates, flat obs vector, valid action mask)"""
    opts = candidates(pallet, boxes, right_align=right_align)
    # downsample the 120 x 80 heightmap into 5 x 5 cm blocks with max and mean height channels (2 x 24 x 16)
    nx, ny = pallet.hmap.shape
    blocks = pallet.hmap.reshape(nx // POOL, POOL, ny // POOL, POOL)
    hm_max = blocks.max(axis=(1, 3)) / pallet.max_height
    hm_mean = blocks.mean(axis=(1, 3)) / pallet.max_height
    hm = np.stack([hm_max, hm_mean], axis=0)

    # normalized (l, w, h) for the next `peek` boxes approaching on the conveyor (zero-padded if fewer remain)
    peek_vec = np.zeros((peek, 3), np.float32)
    for k, b in enumerate(upcoming[:peek]):
        peek_vec[k] = [b.l / 0.6, b.w / 0.6, b.h / 0.4]

    # fill candidate feature rows up to len(opts). Unused rows stay all zeros and get masked out
    feats = np.zeros((N_OPT, N_FEAT), np.float32)
    hmap_mean = float(pallet.hmap.mean())
    for k, (b, pl) in enumerate(opts):
        feats[k] = candidate_features(pallet, b, pl, hmap_mean=hmap_mean)
    mask = np.zeros(N_OPT, bool)
    mask[:len(opts)] = True
    obs = np.concatenate([hm.ravel(), peek_vec.ravel(), feats.ravel()]).astype(np.float32)
    return opts, obs, mask


class _CandidateScorerNet(nn.Module):
    """Permutation-equivariant Transformer scorer (~58k params) that scores each candidate in context of the others"""

    def __init__(self, peek=PEEK):
        super().__init__()
        self.peek_dim = 3 * peek
        self.latent_dim_pi = N_OPT
        self.latent_dim_vf = 64
        # small 2-layer CNN compresses the 2 x 24 x 16 heightmap into a 32-dim board summary
        self.cnn = nn.Sequential(
            nn.Conv2d(HM_CH, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.peek_net = nn.Sequential(nn.Linear(max(self.peek_dim, 1), 16), nn.ReLU())
        ctx_dim = 32 + (16 if self.peek_dim else 0)
        # shared MLP embeds every candidate (21 features + global context) with the exact same weights
        self.cand_enc = nn.Sequential(
            nn.Linear(N_FEAT + ctx_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        # 1 self-attention layer lets candidates compare against each other without caring about slot order
        self.attn = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, activation="gelu", batch_first=True
        )
        self.score_head = nn.Linear(64, 1)
        self.vf_head = nn.Sequential(nn.Linear(ctx_dim + 128, 64), nn.Tanh())

    def _encode(self, obs):
        # slice the flat obs back into heightmap, conveyor peek, and the N_OPT candidate rows
        B = obs.shape[0]
        hm = obs[:, :HM_DIM].reshape(B, HM_CH, HM_NX, HM_NY)
        g = self.cnn(hm)
        if self.peek_dim:
            p = obs[:, HM_DIM:HM_DIM + self.peek_dim]
            g = torch.cat([g, self.peek_net(p)], dim=-1)
        cands = obs[:, HM_DIM + self.peek_dim:].reshape(B, N_OPT, N_FEAT)
        # empty padding rows are all zeros, so sum of abs > 0 identifies real candidates
        valid = cands.abs().sum(dim=-1) > 0
        g_exp = g.unsqueeze(1).expand(-1, N_OPT, -1)
        emb = self.cand_enc(torch.cat([cands, g_exp], dim=-1))
        pad_mask = ~valid
        no_valid = pad_mask.all(dim=1)
        if no_valid.any():
            # unmask slot 0 on all-zero terminal dummy obs so attention softmax doesn't return NaN
            pad_mask = pad_mask.clone()
            pad_mask[no_valid, 0] = False
        emb = self.attn(emb, src_key_padding_mask=pad_mask)
        return g, emb, valid

    def forward(self, obs):
        g, emb, valid = self._encode(obs)
        return self._actor(emb), self._critic(g, emb, valid)

    def _actor(self, emb):
        return self.score_head(emb).squeeze(-1)

    def _critic(self, g, emb, valid):
        # mean and max pool over valid candidates only so the value estimate is invariant to slot order
        v = valid.unsqueeze(-1).float()
        mean_pool = (emb * v).sum(dim=1) / v.sum(dim=1).clamp(min=1.0)
        masked_emb = emb.masked_fill(~valid.unsqueeze(-1), -1e9)
        max_pool = torch.where(valid.any(dim=1, keepdim=True), masked_emb.max(dim=1).values, torch.zeros_like(mean_pool))
        return self.vf_head(torch.cat([g, mean_pool, max_pool], dim=-1))

    def forward_actor(self, obs):
        _, emb, _ = self._encode(obs)
        return self._actor(emb)

    def forward_critic(self, obs):
        g, emb, valid = self._encode(obs)
        return self._critic(g, emb, valid)


class CandidateScorerPolicy(MaskableActorCriticPolicy):
    """SB3 MaskablePPO policy wrapper that plugs _CandidateScorerNet directly into the action and value heads"""

    def __init__(self, observation_space, action_space, lr_schedule, peek=PEEK, **kwargs):
        self._peek = peek
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = _CandidateScorerNet(peek=self._peek)

    def _build(self, lr_schedule):
        self._build_mlp_extractor()
        # _CandidateScorerNet already outputs the N_OPT logits, so skip SB3's extra linear action layer
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            # tiny 0.01 gain on score_head starts the policy near-uniform across valid candidates
            self.mlp_extractor.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.mlp_extractor.score_head.apply(partial(self.init_weights, gain=0.01))
            self.value_net.apply(partial(self.init_weights, gain=1.0))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class PackingEnv(gym.Env):
    """Gymnasium env matching run_realtime: FIFO conveyor, K buffer slots, upstream peek, and 0 rejections"""

    def __init__(self, n_boxes=220, buffer_sizes=(4,), max_height=DEFAULT_HEIGHT, soft_over=DEFAULT_SOFT_OVER,
                 arm=True, seed=None, w_bridge=W_BRIDGE, w_spire=W_SPIRE, w_trap=W_TRAP, w_rough=W_ROUGH,
                 w_sliver=W_SLIVER, w_edge=W_EDGE, w_plateau=W_PLATEAU, w_shadow=W_SHADOW, w_over=W_OVER,
                 peek=PEEK, held_out=False, right_align=True):
        self.n_boxes, self.buffer_sizes, self.max_height = n_boxes, buffer_sizes, max_height
        self.soft_over, self.arm, self.right_align = soft_over, arm, right_align
        self.peek, self.held_out = peek, held_out
        self.weights = dict(w_bridge=w_bridge, w_spire=w_spire, w_trap=w_trap, w_rough=w_rough,
                            w_sliver=w_sliver, w_edge=w_edge, w_plateau=w_plateau, w_shadow=w_shadow, w_over=w_over)
        self.rng = np.random.default_rng(seed)
        obs_dim = HM_DIM + 3 * peek + N_OPT * N_FEAT
        self.observation_space = gym.spaces.Box(-1.0, 2.0, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Discrete(N_OPT)

    def _next(self):
        return self.stream.pop(0) if self.stream else None

    def _advance(self):
        # top up any empty buffer slots from the conveyor before building the next decision menu
        while self.station and len(self.buffer) < self.k:
            self.buffer.append(self.station)
            self.station = self._next()
        self.cands = ([self.station] if self.station else []) + self.buffer
        self.opts, self.obs, self.mask = encode(
            self.pallet, self.cands, self.stream[:self.peek], peek=self.peek, right_align=self.right_align
        )
        # episode ends cleanly as soon as none of the available boxes fit
        return not self.opts

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.stream = generate(self.n_boxes, rng=self.rng, held_out=self.held_out)
        self.k = int(self.rng.choice(self.buffer_sizes))
        self.pallet = Pallet(max_height=self.max_height, arm=self.arm, soft_over=self.soft_over)
        self.station, self.buffer = self._next(), []
        self._advance()
        return self.obs, {}

    def step(self, action):
        box, pl = self.opts[int(action)]
        reward = placement_reward(self.pallet, box, pl, **self.weights)
        self.pallet.place(pl)
        # if we placed the station box, pull the next conveyor box. Otherwise free the buffer slot and slide station into it
        if self.station is not None and box.id == self.station.id:
            self.station = self._next()
        else:
            self.buffer.remove(box)
            if self.station:
                self.buffer.append(self.station)
                self.station = self._next()
        done = self._advance()
        return self.obs, reward, done, False, {}

    def action_masks(self):
        return self.mask


def _step_boxes(boxes, upcoming, placed_box):
    """Remove placed_box from the available set and pull the next peeked box off the conveyor (matching run_realtime)"""
    rem = [b for b in boxes if b.id != placed_box.id]
    if upcoming:
        return [upcoming[0]] + rem, upcoming[1:]
    return rem, ()


def _eval_batch(model, obs_list, mask_list):
    """Run one batched forward pass for all active beam nodes and return (masked_logits, values)"""
    obs_t = torch.as_tensor(np.asarray(obs_list, dtype=np.float32))
    with torch.no_grad():
        pi_lat, vf_lat = model.policy.mlp_extractor(obs_t)
        logits = model.policy.action_net(pi_lat).numpy()
        values = model.policy.value_net(vf_lat).squeeze(-1).numpy()
    # mask invalid action slots to -inf so argsort never picks a padded zero row
    masks = np.asarray(mask_list, dtype=bool)
    logits = np.where(masks, logits, -np.inf)
    return logits, values


def heuristic_beam_policy(beam=4, depth=2, branch=4, peek=PEEK, gamma=0.998, w_over=1.8):
    """Non-RL lookahead baseline: branches on the top brick-key candidates and maximizes discounted placement_reward"""
    def policy(pallet, boxes, upcoming=()):
        root_opts = candidates(pallet, boxes, right_align=True)
        if not root_opts:
            return None
        # with lookahead turned off, just pick the highest 1-step reward among the top `branch` options
        if depth <= 1 or beam <= 1:
            return max(root_opts[:branch], key=lambda o: placement_reward(pallet, o[0], o[1], w_over=w_over))
        # expand the first step and carry each branch's original root move along as `first`
        nodes = []
        for box, pl in root_opts[:branch]:
            r = placement_reward(pallet, box, pl, w_over=w_over)
            p_next = pallet.copy()
            p_next.place(pl)
            nb, nu = _step_boxes(boxes, upcoming, box)
            nodes.append(((box, pl), p_next, nb, nu, r, False))
        # roll forward `depth - 1` more steps, pruning back to the top `beam` sequences after each step
        for step in range(1, depth):
            g = gamma ** step
            nxt = []
            for first, p, bs, up, acc, done in nodes:
                if done:
                    nxt.append((first, p, bs, up, acc, True))
                    continue
                opts = candidates(p, bs, right_align=True)
                if not opts:
                    # small dead-end penalty so the search avoids moves that jam the pallet early
                    nxt.append((first, p, bs, up, acc - 0.05 * g, True))
                    continue
                for box, pl in opts[:branch]:
                    r = placement_reward(p, box, pl, w_over=w_over)
                    p_next = p.copy()
                    p_next.place(pl)
                    nb, nu = _step_boxes(bs, up, box)
                    nxt.append((first, p_next, nb, nu, acc + g * r, False))
            nxt.sort(key=lambda x: x[4], reverse=True)
            nodes = nxt[:beam]
        return max(nodes, key=lambda x: x[4])[0]
    policy.peek = peek
    return policy


def load_policy(path, beam=1, depth=1, branch=3, gamma=0.998, w_over=1.8):
    """Load a saved MaskablePPO model into policy(pallet, boxes, upcoming=()). Setting beam > 1 and depth > 1 turns on RL-guided beam search"""
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load(path, device="cpu")
    n_peek = (model.observation_space.shape[0] - HM_DIM - N_OPT * N_FEAT) // 3

    def policy(pallet, boxes, upcoming=()):
        opts, obs, mask = encode(pallet, boxes, upcoming, peek=n_peek)
        if not opts:
            return None
        # default fast path: normal 1-step greedy action from the actor
        if depth <= 1 or beam <= 1:
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            return opts[int(action)]
        # expand the top `branch` root moves ranked by the actor's logits
        logits, _ = _eval_batch(model, [obs], [mask])
        top = np.argsort(logits[0])[::-1][:min(branch, len(opts))]
        nodes = []
        for a in top:
            box, pl = opts[int(a)]
            r = placement_reward(pallet, box, pl, w_over=w_over)
            p_next = pallet.copy()
            p_next.place(pl)
            nb, nu = _step_boxes(boxes, upcoming, box)
            nodes.append(((box, pl), p_next, nb, nu, r, False))
        # expand deeper levels in one batched forward pass per depth
        for step in range(1, depth):
            g = gamma ** step
            enc = [encode(p, bs, up, peek=n_peek) if not done else ([], None, None)
                   for _, p, bs, up, _, done in nodes]
            live_idx = [i for i, (o, _, _) in enumerate(enc) if o]
            if live_idx:
                live_logits, live_vals = _eval_batch(model, [enc[i][1] for i in live_idx], [enc[i][2] for i in live_idx])
                by_i = {i: (live_logits[k], float(live_vals[k])) for k, i in enumerate(live_idx)}
            else:
                by_i = {}
            # rank frontier nodes by accumulated reward plus discounted critic value before pruning to `beam`
            scored = [(node[4] + g * (by_i[i][1] if i in by_i else 0.0), i, node) for i, node in enumerate(nodes)]
            scored.sort(key=lambda x: x[0], reverse=True)
            nxt = []
            for _, i, (first, p, bs, up, acc, done) in scored[:beam]:
                if i not in by_i:
                    nxt.append((first, p, bs, up, acc, True))
                    continue
                child_opts = enc[i][0]
                child_top = np.argsort(by_i[i][0])[::-1][:min(branch, len(child_opts))]
                for a in child_top:
                    box, pl = child_opts[int(a)]
                    r = placement_reward(p, box, pl, w_over=w_over)
                    p_next = p.copy()
                    p_next.place(pl)
                    nb, nu = _step_boxes(bs, up, box)
                    nxt.append((first, p_next, nb, nu, acc + g * r, False))
            nodes = nxt
        # evaluate every leaf state with the critic so the final choice accounts for remaining pallet value
        g_leaf = gamma ** depth
        enc = [encode(p, bs, up, peek=n_peek) if not done else ([], None, None)
               for _, p, bs, up, _, done in nodes]
        live_idx = [i for i, (o, _, _) in enumerate(enc) if o]
        vals = {}
        if live_idx:
            _, live_vals = _eval_batch(model, [enc[i][1] for i in live_idx], [enc[i][2] for i in live_idx])
            vals = {i: float(live_vals[k]) for k, i in enumerate(live_idx)}
        best = max(range(len(nodes)), key=lambda i: nodes[i][4] + g_leaf * vals.get(i, 0.0))
        return nodes[best][0]
    policy.peek = n_peek
    return policy

