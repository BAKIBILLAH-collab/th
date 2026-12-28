"""Metrics analysis + figures.   python analyze.py --runs runs --out analysis"""
import argparse, glob, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ORDER = ["ppo", "ppo_icm", "diayn", "hier_free", "hier", "full_nocount", "full", "full_replay", "full_mcmc"]

def load(runs):
    ev, tr = [], []
    for d in glob.glob(os.path.join(runs, "*", "seed*")):
        v, s = d.split(os.sep)[-2], int(d.split("seed")[-1])
        e = pd.read_csv(os.path.join(d, "eval_log.csv")); e["variant"], e["seed"] = v, s; ev.append(e)
        t = pd.read_csv(os.path.join(d, "train_log.csv")); t["variant"], t["seed"] = v, s; tr.append(t)
    return pd.concat(ev), pd.concat(tr)

def per_run_metrics(ev, tr, thr=0.5):
    rows = []
    for (v, s), e in ev.groupby(["variant", "seed"]):
        e = e.sort_values("step"); shift = e[e.phase == 1].step.min()
        pre, post = e[e.phase == 0], e[e.phase == 1]
        peakA = pre.succ_A.max(); finA, finB = e.succ_A.iloc[-1], e.succ_B.iloc[-1]
        rec = post[post.succ_B >= thr]
        t = tr[(tr.variant == v) & (tr.seed == s)]
        firstA = t[(t.phase == 0) & (t.succ > 0)]
        firstB = t[(t.phase == 1) & (t.succ > 0)]
        last = t[t.step > 0.8 * t.step.max()]
        rows.append(dict(variant=v, seed=s,
            pre_AUC_succA=np.trapezoid(pre.succ_A, pre.step) / max(pre.step.max() - pre.step.min(), 1),
            peak_succ_A=peakA, final_succ_A=finA, final_succ_B=finB,
            retention=finA / peakA if peakA > 0 else np.nan,
            adapt_steps=(rec.step.min() - shift) if len(rec) else np.nan,
            first_discovery_A=firstA.step.min() if len(firstA) else np.nan,
            first_discovery_B_after_shift=firstB.step.min() - shift if len(firstB) else np.nan,
            final_steps_to_goal_A=e.steps_to_goal_A.iloc[-1],
            final_steps_to_goal_B=e.steps_to_goal_B.iloc[-1],
            final_mi_A=e.mi_A.iloc[-1], final_mi_B=e.mi_B.iloc[-1],
            useful_skills=(e.useful_A.iloc[-1] + e.useful_B.iloc[-1]) / 2,
            coverage=(e.cov_A.iloc[-1] + e.cov_B.iloc[-1]) / 2,
            compose_gain=np.nanmean([e.compose_gain_A.iloc[-1], e.compose_gain_B.iloc[-1]]),
            train_ret_std=last.ret.std(), mean_beta=t.beta.mean(),
            steps_per_sec=t.step.max() / t.wall.max()))
    return pd.DataFrame(rows)

def summary(m):
    cols = [c for c in m.columns if c not in ("variant", "seed")]
    g = m.groupby("variant")[cols]
    mean = g.mean().round(3).astype(object).fillna("n/a").astype(str)
    std = g.std().round(3).astype(object).fillna("n/a").astype(str)
    s = mean + " ± " + std
    return s.reindex([v for v in ORDER if v in s.index])

def tests(m, ref):
    out = []
    for metric in ["pre_AUC_succA", "final_succ_A", "final_succ_B", "retention", "final_mi_A", "adapt_steps"]:
        for v in m.variant.unique():
            if v == ref or ref not in m.variant.values: continue
            a, b = m[m.variant == v][metric].dropna(), m[m.variant == ref][metric].dropna()
            if len(a) > 1 and len(b) > 1:
                t, p = stats.ttest_ind(a, b, equal_var=False)
                out.append(dict(metric=metric, variant=v, vs=ref, mean_diff=a.mean() - b.mean(), p_value=p))
    return pd.DataFrame(out)

def curve(ax, ev, col, title, shift):
    for v in [x for x in ORDER if x in ev.variant.unique()]:
        d = ev[ev.variant == v].groupby("step")[col].agg(["mean", "std"]).fillna(0)
        ax.plot(d.index, d["mean"], label=v); ax.fill_between(d.index, d["mean"] - d["std"], d["mean"] + d["std"], alpha=0.12)
    ax.axvline(shift, color="k", ls="--", lw=0.8); ax.set_title(title); ax.set_xlabel("env steps")

def main(runs, out):
    os.makedirs(out, exist_ok=True)
    ev, tr = load(runs); shift = ev[ev.phase == 1].step.min()
    m = per_run_metrics(ev, tr); m.to_csv(f"{out}/per_run_metrics.csv", index=False)
    s = summary(m); s.to_csv(f"{out}/summary.csv"); open(f"{out}/summary.md", "w").write(s.T.to_markdown())
    print(s.T.to_string())
    for ref in ["ppo_icm", "hier"]:
        t = tests(m, ref)
        if len(t): t.to_csv(f"{out}/ttests_vs_{ref}.csv", index=False); print(f"\nWelch t-tests vs {ref}\n", t.round(4).to_string(index=False))

    fig, ax = plt.subplots(2, 4, figsize=(21, 9)); ax = ax.ravel()
    curve(ax[0], ev, "succ_A", "Goal success – layout A (retention after shift)", shift)
    curve(ax[1], ev, "succ_B", "Goal success – layout B (adaptation)", shift)
    curve(ax[2], ev, "mi_A", "Skill diversity I(Z;Δpos) bits – layout A", shift)
    curve(ax[3], ev, "cov_A", "State coverage – layout A", shift)
    curve(ax[4], ev, "useful_A", "# distinct useful skills – layout A", shift)
    curve(ax[5], ev, "compose_gain_B", "Composition gain (hier − best single skill), B", shift)
    for v in [x for x in ORDER if x in tr.variant.unique()]:
        d = tr[tr.variant == v].copy(); d["bin"] = (d.step // 10000) * 10000
        g = d.groupby("bin").beta.mean(); ax[6].plot(g.index, g.values, label=v)
    ax[6].axvline(shift, color="k", ls="--", lw=0.8); ax[6].set_title("Curiosity coefficient β_t"); ax[6].set_xlabel("env steps")
    cols = ["retention", "final_succ_B", "final_mi_A"]
    x = np.arange(len(cols)); vs = [v for v in ORDER if v in m.variant.unique()]
    for i, v in enumerate(vs):
        d = m[m.variant == v]
        ax[7].bar(x + i * 0.8 / len(vs), d[cols].mean(), 0.8 / len(vs), yerr=d[cols].std(), label=v)
    ax[7].set_xticks(x + 0.4); ax[7].set_xticklabels(cols); ax[7].set_title("Final summary")
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{out}/metrics.png", dpi=130); plt.close()

    # per-skill visitation heat-maps (seed 0 of the most complete variant available)
    for v in ["full", "hier", "diayn"]:
        f = os.path.join(runs, v, "seed0", "hist.npz")
        if os.path.exists(f):
            h = np.load(f); K = h["skillvisit_A"].shape[0]
            fig, axs = plt.subplots(2, K, figsize=(2.3 * K, 5))
            for r, L in enumerate("AB"):
                for k in range(K):
                    a = axs[r, k] if K > 1 else axs[r]
                    a.imshow(h[f"skillvisit_{L}"][k], cmap="viridis"); a.contour(h[f"grid_{L}"], levels=[0.5], colors="r", linewidths=0.6)
                    a.set_xticks([]); a.set_yticks([]); a.set_title(f"layout {L} skill {k}", fontsize=8)
            plt.suptitle(f"Skill state-visitation ({v}, seed 0; red = obstacles)"); plt.tight_layout()
            plt.savefig(f"{out}/skills_{v}.png", dpi=130); plt.close()
    print(f"\nSaved tables and figures in {out}/")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="analysis")
    a = ap.parse_args(); main(a.runs, a.out)
