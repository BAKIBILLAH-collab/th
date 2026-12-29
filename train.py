"""Train one (variant, seed) run and log metrics.

Usage:  python train.py --variant full --seed 0 --steps 200000 --shift 100000 --out runs
Outputs in runs/<variant>/seed<k>/: train_log.csv, eval_log.csv, hist.npz, model.pt, config.json
"""
import argparse, json, os, time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from env import GridWorld, TRAIN_SEEDS, VALIDATION_SEEDS, unannounced_layout_stream
from agent import Agent, Config, PRESETS
from context_analysis import detection_metrics


def _training_layout_seeds(seed):
    return (
        TRAIN_SEEDS[seed % len(TRAIN_SEEDS)],
        TRAIN_SEEDS[(seed + 100) % len(TRAIN_SEEDS)],
    )


def _validation_layout_seeds():
    return VALIDATION_SEEDS


def _training_phase_metrics(metrics, shifted):
    metrics["train_adaptation_success"] = (
        metrics["train_succ_B"] if shifted else metrics["train_succ_A"]
    )
    metrics["train_retention_success"] = (
        metrics["train_succ_A"] if shifted else np.nan
    )
    return metrics


def run_episode(agent, env, fixed_z=None, start=None, n_steps=None):
    c, rng = agent.cfg, agent.rng
    agent.reset_context()
    obs = env.reset(start); visited = {tuple(env.pos)}; z = 0; success = False
    steps = 0
    for t in range(n_steps if n_steps is not None else env.max_steps):
        steps = t + 1
        if fixed_z is not None:
            z = fixed_z
        elif c.use_hier and t % c.option_len == 0:
            z = agent.select_skill_eval(obs)
        elif t == 0:
            z = int(rng.randint(agent.K)) if c.use_diayn else 0
        action = agent.act_eval(obs, z)
        next_obs, r, done, info = env.step(action)
        agent.observe_context_transition(obs, action)
        obs = next_obs
        visited.add(tuple(env.pos))
        if done:
            success = info["success"]; break
    return success, visited, steps


def skill_table(agent, env, n_starts=40):
    """Run each skill for option_len steps from random free cells -> displacement histogram per skill."""
    c, rng = agent.cfg, agent.rng
    cells = [p for p in env.free_cells() if p != env.goal]
    starts = [cells[i] for i in rng.choice(len(cells), n_starts, replace=False)]
    disp = np.zeros((agent.K, n_starts, 2))
    for z in range(agent.K):
        for i, s in enumerate(starts):
            agent.reset_context()
            env.reset(s); obs = env._obs()
            for _ in range(c.option_len):
                action = agent.act_eval(obs, z)
                next_obs, _, done, _ = env.step(action)
                agent.observe_context_transition(obs, action)
                obs = next_obs
                if done: break
            disp[z, i] = env.pos - np.array(s)
    return disp


def skill_metrics(disp):
    K, n, _ = disp.shape
    if K == 1:
        return 0.0, 1
    keys = [[tuple(d) for d in disp[z]] for z in range(K)]
    allk = sorted({k for ks in keys for k in ks})
    cnt = np.array([[ks.count(k) for k in allk] for ks in keys], float)
    pzd = cnt / cnt.sum(1, keepdims=True)                      # p(delta | z)
    pd_ = pzd.mean(0)                                          # p(delta), z uniform
    nz = pzd > 0
    mi = (pzd[nz] * np.log2(pzd[nz] / np.broadcast_to(pd_, pzd.shape)[nz])).sum() / K
    mean = disp.mean(1)
    useful = 0
    for z in range(K):
        if np.linalg.norm(mean[z]) >= 2.0 and all(np.linalg.norm(mean[z] - mean[j]) >= 2.0 for j in range(z) if np.linalg.norm(mean[j]) >= 2.0):
            useful += 1
    return float(mi), useful


@torch.no_grad()
def evaluate(agent, seed, n_eps=20, with_hist=False):
    agent_rng_state = agent.rng.get_state()
    torch_rng_state = torch.get_rng_state()
    context_history = list(agent.context_history)
    try:
        return _evaluate(agent, seed, n_eps, with_hist)
    finally:
        agent.rng.set_state(agent_rng_state)
        torch.set_rng_state(torch_rng_state)
        agent.context_history.clear()
        agent.context_history.extend(context_history)


def _evaluate(agent, seed, n_eps=20, with_hist=False):
    c, out, hist = agent.cfg, {}, {}
    train_layouts = _training_layout_seeds(seed)
    for lid, lname in zip(train_layouts, ("A", "B")):
        env = GridWorld(seed=lid, split="train")
        res = [run_episode(agent, env) for _ in range(n_eps)]
        out[f"train_succ_{lname}"] = float(np.mean([r[0] for r in res]))
        out[f"train_cov_{lname}"] = float(np.mean([len(r[1]) for r in res]) / len(env.free_cells()))
        successful_steps = [r[2] for r in res if r[0]]
        out[f"train_steps_to_goal_{lname}"] = float(np.mean(successful_steps)) if successful_steps else np.nan
        disp = skill_table(agent, env)
        out[f"train_mi_{lname}"], out[f"train_useful_{lname}"] = skill_metrics(disp)
        if agent.K > 1:
            best = max(np.mean([run_episode(agent, env, fixed_z=z)[0] for _ in range(4)]) for z in range(agent.K))
            out[f"train_best_skill_succ_{lname}"] = float(best)
            out[f"train_compose_gain_{lname}"] = out[f"train_succ_{lname}"] - float(best) if c.use_hier else np.nan
        else:
            out[f"train_best_skill_succ_{lname}"] = out[f"train_succ_{lname}"]
            out[f"train_compose_gain_{lname}"] = np.nan
        if with_hist:                                       # state-visit heat-maps per skill
            H = np.zeros((agent.K, env.size, env.size))
            for z in range(agent.K):
                for _ in range(6):
                    _, vis, _ = run_episode(agent, env, fixed_z=z, n_steps=60)
                    for (x, y) in vis: H[z, y, x] += 1
            hist[f"train_skillvisit_{lname}"] = H
    validation_results, validation_free_cells = [], []
    for layout_seed in _validation_layout_seeds():
        env = GridWorld(seed=layout_seed, split="validation")
        validation_results.append(run_episode(agent, env))
        validation_free_cells.append(len(env.free_cells()))
    out["validation_success"] = float(np.mean([row[0] for row in validation_results]))
    out["validation_coverage"] = float(np.mean([
        len(result[1]) / free_cells
        for result, free_cells in zip(validation_results, validation_free_cells)
    ]))
    successful_steps = [row[2] for row in validation_results if row[0]]
    out["validation_steps_to_goal"] = (
        float(np.mean(successful_steps)) if successful_steps else np.nan
    )
    if with_hist:
        validation_env = GridWorld(seed=VALIDATION_SEEDS[0], split="validation")
        hist["validation_grid"] = validation_env.grid
    return out, hist


def train(variant, seed, steps, shift, out_dir, eval_every, overrides=None):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    cfg = Config.from_preset(variant, **(overrides or {}))
    train_seeds = _training_layout_seeds(seed)
    base_env = GridWorld(seed=train_seeds[0])
    env, stream_state = unannounced_layout_stream(
        base_env, train_seeds[1], shift
    )
    agent = Agent(
        cfg, base_env.obs_dim, base_env.N_ACTIONS, base_env.N_SCENARIOS, seed=seed
    )
    path = os.path.join(out_dir, variant, f"seed{seed}"); os.makedirs(path, exist_ok=True)
    json.dump(asdict(cfg), open(os.path.join(path, "config.json"), "w"), indent=1)
    tr_rows, ev_rows, shifted, t0 = [], [], False, time.time()
    switch_step = None
    next_eval = 0
    while agent.total_steps < steps:
        if not shifted and stream_state["actual_switch_step"] is not None:
            shifted = True
            switch_step = stream_state["actual_switch_step"]
        if agent.total_steps >= next_eval:
            m, _ = evaluate(agent, seed)
            _training_phase_metrics(m, shifted)
            m.update(step=agent.total_steps, phase=int(shifted), wall=time.time() - t0)
            ev_rows.append(m); next_eval += eval_every
            print(f"[{variant} s{seed}] step {agent.total_steps:>7} "
                  f"trainA={m['train_succ_A']:.2f} trainB={m['train_succ_B']:.2f} "
                  f"validation={m['validation_success']:.2f} "
                  f"miA={m['train_mi_A']:.2f} beta={agent.beta:.3f} "
                  f"({m['wall']:.0f}s)", flush=True)
        B, H, st = agent.collect(env)
        st = agent.update(B, H, st)
        if not shifted and stream_state["actual_switch_step"] is not None:
            shifted = True
            switch_step = stream_state["actual_switch_step"]
        stable_steps = switch_step if switch_step is not None else agent.total_steps
        st.update(detection_metrics(agent.detector.fire_steps, switch_step, stable_steps))
        st.update(step=agent.total_steps, phase=int(shifted), wall=time.time() - t0)
        tr_rows.append(st)
    m, hist = evaluate(agent, seed, with_hist=True)
    _training_phase_metrics(m, shifted)
    m.update(step=agent.total_steps, phase=int(shifted), wall=time.time() - t0)
    ev_rows.append(m)
    pd.DataFrame(tr_rows).to_csv(os.path.join(path, "train_log.csv"), index=False)
    pd.DataFrame(ev_rows).to_csv(os.path.join(path, "eval_log.csv"), index=False)
    np.savez(os.path.join(path, "hist.npz"), **hist)
    torch.save(agent.state_dict(), os.path.join(path, "model.pt"))
    print(f"[{variant} s{seed}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--shift", type=int, default=100_000, help="step at which layout A -> B")
    ap.add_argument("--eval_every", type=int, default=20_000)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    train(a.variant, a.seed, a.steps, a.shift, a.out, a.eval_every)
