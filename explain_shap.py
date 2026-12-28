"""Optional SHAP analysis of the scenario classifier (explains the classifier only; it does not choose PPO/ICM/MCMC).
python explain_shap.py --run runs/full/seed0 --out analysis
Uses shap.GradientExplainer if `shap` is installed, else gradient x input as a fallback."""
import argparse, json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from env import GridWorld
from agent import Agent, Config
from models import ScenarioNet


def fit_analysis_classifier(agent, observations, labels, epochs=100):
    labels = torch.as_tensor(labels, dtype=torch.long)
    optimizer = torch.optim.Adam(agent.clf.parameters(), lr=1e-3)
    for _ in range(epochs):
        order = torch.randperm(len(observations))
        for start in range(0, len(order), 128):
            indices = order[start:start + 128]
            with torch.no_grad():
                h = agent.enc(observations[indices])
            loss = torch.nn.functional.cross_entropy(
                agent.clf(h), labels[indices]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def main(run, out):
    cfg = Config(**json.load(open(os.path.join(run, "config.json"))))
    env = GridWorld(); agent = Agent(cfg, env.obs_dim)
    agent.load_state_dict(torch.load(os.path.join(run, "model.pt")))
    net = ScenarioNet(agent.enc, agent.clf).eval()
    X, y = [], []
    for lid in (1000, 1001):
        e = GridWorld(seed=lid, split="validation")
        for _ in range(15):
            agent.reset_context()
            o = e.reset(); z = 0
            for t in range(e.max_steps):
                if cfg.use_hier and t % cfg.option_len == 0: z = agent.select_skill_eval(o)
                action = agent.act_eval(o, z)
                next_obs, _, d, info = e.step(action)
                agent.observe_context_transition(o, action)
                o = next_obs
                X.append(o); y.append(info["scenario"])
                if d: break
    X = torch.tensor(np.array(X)); y = np.array(y)
    fit_analysis_classifier(agent, X, y)
    acc = (net(X).argmax(-1).numpy() == y).mean(); print(f"scenario classifier accuracy on rollouts: {acc:.3f}")
    try:
        import shap
        bg = X[torch.randperm(len(X))[:100]]; sel = X[torch.randperm(len(X))[:300]]
        sv = shap.GradientExplainer(net, bg).shap_values(sel)
        sv = np.stack(sv, -1) if isinstance(sv, list) else sv            # (n, feat, class)
        method = "SHAP (GradientExplainer)"
    except Exception as ex:
        print("shap unavailable/failed (", type(ex).__name__, ") -> gradient x input fallback")
        xs = X[:300].clone().requires_grad_(True); p = net(xs); sv = []
        for c in range(4):
            g, = torch.autograd.grad(p[:, c].sum(), xs, retain_graph=True); sv.append((g * xs).detach().numpy())
        sv = np.stack(sv, -1); method = "gradient x input (fallback)"
    groups = {
        "agent position": slice(0, 2),
        "local obstacles (5x5)": slice(2, 27),
        "episode visit map (5x5)": slice(27, 52),
    }
    names = GridWorld.SCENARIO_NAMES
    imp = np.array([[np.abs(sv[:, s, c]).sum(1).mean() for c in range(4)] for s in groups.values()])
    fig, ax = plt.subplots(figsize=(8, 4)); w = 0.2
    for c in range(4): ax.bar(np.arange(len(groups)) + c * w, imp[:, c], w, label=names[c])
    ax.set_xticks(np.arange(len(groups)) + 0.3); ax.set_xticklabels(groups.keys()); ax.legend(); ax.set_title(f"Feature-group importance per scenario – {method}")
    os.makedirs(out, exist_ok=True); plt.tight_layout(); plt.savefig(os.path.join(out, "shap_scenario.png"), dpi=130)
    print(dict(zip(groups, imp.sum(1).round(4))))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", default="analysis")
    a = ap.parse_args(); main(a.run, a.out)
