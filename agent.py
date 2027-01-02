"""The coordinated agent. One class wires every component of the architecture together.

Information flow per update
    env obs -> StateEncoder -> h
    h -> ScenarioClassifier (aux, SHAP target) ; h -> ICM -> r_int ; (pos, dpos) -> Discriminator -> r_div
    CuriosityController(context, ICM error, progress, diversity, change flag) -> beta_t
    low-level PPO (skill-conditioned)  reward = ext_coef*r_ext + diayn_coef*r_div + beta_t*r_int
                                                 r_ext + beta_t*r_int + diayn_coef*r_div    (flat variants)
    high-level PPO (option selection)   reward = sum_ext + beta_t*sum_int over the option
    optional MCMC posterior over "best beta" scales the controller's exploration noise
    on environment change: EWC consolidation or policy-distillation replay
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from models import (StateEncoder, PPOTrainedMemory, R0RecurrentBackbone, RL2Memory, ScenarioClassifier, ActorCritic, HighLevel, ICM,
                    Discriminator, CuriosityController, EnvContextEncoder,
                    ChangeDetector)

PPO_MEMORY_WINDOW = 16

PRESETS = {
    "ppo":         dict(use_icm=False, use_diayn=False, use_hier=False, adaptive=False, continual="none", context_dim=0),
    "ppo_icm":     dict(use_icm=True,  use_diayn=False, use_hier=False, adaptive=False, continual="none"),
    "diayn":       dict(use_icm=True,  use_diayn=True,  use_hier=False, adaptive=False, continual="none"),
    "hier_free":   dict(use_icm=True,  use_diayn=True,  use_hier=True,  adaptive=False, continual="none", low_ext_coef=0.0),
    "hier":        dict(use_icm=True,  use_diayn=True,  use_hier=True,  adaptive=False, continual="none"),
    "full":        dict(use_icm=True,  use_diayn=True,  use_hier=True,  adaptive=True,  continual="ewc", use_count_novelty=True),
    "full_nocount":dict(use_icm=True,  use_diayn=True,  use_hier=True,  adaptive=True,  continual="ewc"),
    "full_replay": dict(use_icm=True,  use_diayn=True,  use_hier=True,  adaptive=True,  continual="replay", use_count_novelty=True),
    "full_mcmc":   dict(use_icm=True,  use_diayn=True,  use_hier=True,  adaptive=True,  continual="ewc", use_mcmc=True, use_count_novelty=True),
}


@dataclass
class Config:
    name: str = "full"
    use_icm: bool = True
    use_diayn: bool = True
    use_hier: bool = True
    adaptive: bool = True
    use_count_novelty: bool = False
    use_mcmc: bool = False
    continual: str = "ewc"            # none | ewc | replay
    low_ext_coef: float = 1.0
    n_skills: int = 6
    option_len: int = 10
    h_dim: int = 64
    context_dim: int = 32
    use_context_input: bool = True
    use_ppo_memory: bool = False
    use_rl2_memory: bool = False
    use_r0_backbone: bool = False
    memory_window: int = 16
    curiosity_schedule: str = "fixed"  # fixed | linear_anneal
    curiosity_anneal_steps: int = 1_000_000
    beta_floor: float = 0.0
    use_competence_curriculum: bool = False
    curriculum_epsilon: float = 0.1
    icm_representation: str = "isolated"  # isolated | shared
    n_steps: int = 512                # min rollout length per update
    epochs: int = 4
    minibatch: int = 128
    lr: float = 5e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    beta_fixed: float = 0.01
    beta_max: float = 0.03
    count_novelty_coef: float = 1.0
    diayn_coef: float = 0.2
    ewc_lambda: float = 100.0
    replay_coef: float = 1.0
    use_replay: bool = False

    def __post_init__(self):
        if self.use_competence_curriculum and (
            not self.use_hier or not self.use_diayn
        ):
            raise ValueError(
                "Competence curriculum requires both hierarchy and DIAYN skills"
            )
        if self.icm_representation not in ("isolated", "shared"):
            raise ValueError(
                "icm_representation must be 'isolated' or 'shared'"
            )
        if self.continual not in ("none", "ewc", "replay"):
            raise ValueError("continual must be none, ewc, or replay")

    @staticmethod
    def from_preset(name, **over):
        return Config(name=name, **{**PRESETS[name], **over})


def gae(r, v, done, last_v, gamma, lam, bootstrap_values=None,
        episode_end=None):
    T = len(r)
    adv, g = np.zeros(T, np.float32), 0.0
    boundaries = done if episode_end is None else episode_end
    for t in reversed(range(T)):
        if bootstrap_values is not None and bootstrap_values[t] is not None:
            nv = bootstrap_values[t]
        else:
            nv = last_v if t == T - 1 else v[t + 1]
        nonterminal = 1.0 - done[t]
        continues = 1.0 - boundaries[t]
        delta = r[t] + gamma * nv * nonterminal - v[t]
        g = delta + gamma * lam * continues * g
        adv[t] = g
    return adv, adv + v


class BetaPosterior:
    """4. MCMC (random-walk Metropolis) over a Bayesian quadratic model
       meta_reward ~ N(w0 + w1*b + w2*b^2, 1),  w ~ N(0, 2^2 I).
    Returns the posterior std of the argmax-beta: how unsure are we about the best curiosity level?"""
    def __init__(self, seed=0):
        self.x, self.y, self.rng = [], [], np.random.RandomState(seed)

    def add(self, b_norm, rm):
        self.x.append(b_norm); self.y.append(rm)

    def uncertainty(self, n_iter=600, burn=200):
        if len(self.x) < 12:
            return 1.0
        x, y = np.array(self.x[-100:]), np.array(self.y[-100:])
        y = (y - y.mean()) / (y.std() + 1e-8)
        X = np.stack([np.ones_like(x), x, x ** 2], 1)
        logp = lambda w: -0.5 * np.sum((y - X @ w) ** 2) - 0.5 * np.sum(w ** 2) / 4.0
        w, lp, samples = np.zeros(3), None, []
        lp = logp(w)
        for i in range(n_iter):
            prop = w + self.rng.normal(0, 0.15, 3)
            lp2 = logp(prop)
            if math.log(self.rng.rand() + 1e-12) < lp2 - lp:
                w, lp = prop, lp2
            if i >= burn and i % 4 == 0:
                samples.append(w.copy())
        grid = np.linspace(0, 1, 21)
        pred = np.array(samples) @ np.stack([np.ones_like(grid), grid, grid ** 2])
        return float(np.std(grid[pred.argmax(1)]))


class Agent:
    def __init__(self, cfg: Config, obs_dim, n_actions=4, n_scen=4, seed=0):
        self.cfg, self.nA = cfg, n_actions
        self.obs_dim = obs_dim
        self.K = cfg.n_skills if cfg.use_diayn else 1
        self.rng = np.random.RandomState(seed)
        c = cfg
        memory_only_ppo = (
            (c.use_ppo_memory or c.use_rl2_memory or c.use_r0_backbone)
            and c.context_dim == 0
            and not c.use_icm
            and not c.use_diayn
            and not c.use_hier
            and not c.adaptive
            and not c.use_count_novelty
            and not c.use_mcmc
            and c.continual == "none"
        )
        self.enc = (
            RL2Memory(obs_dim, n_actions, c.h_dim, c.memory_window)
            if c.use_rl2_memory
            else R0RecurrentBackbone(
                obs_dim, c.h_dim, c.memory_window
            )
            if c.use_r0_backbone
            else PPOTrainedMemory(obs_dim, c.h_dim)
            if c.use_ppo_memory
            else StateEncoder(obs_dim, c.h_dim)
        )
        self.env_context = (
            EnvContextEncoder(obs_dim, n_actions, c.context_dim)
            if c.context_dim > 0 else None
        )
        self.ac = ActorCritic(
            c.h_dim, self.K, n_actions, c.context_dim,
            direct_input=memory_only_ppo,
        )
        self.high = HighLevel(c.h_dim, self.K, c.context_dim) if c.use_hier else None
        self.icm = (
            ICM(
                c.h_dim,
                n_actions,
                representation=c.icm_representation,
            )
            if c.use_icm else None
        )
        self.disc = Discriminator(4, self.K) if c.use_diayn else None
        unused_classifier_rng = (
            torch.get_rng_state().clone() if memory_only_ppo else None
        )
        self.clf = ScenarioClassifier(c.h_dim, n_scen)
        if unused_classifier_rng is not None:
            torch.set_rng_state(unused_classifier_rng)
        p = lambda *ms: [q for m in ms for q in m.parameters()]
        low_modules = [self.enc, self.ac]
        if self.icm is not None:
            low_modules.append(self.icm)
        if self.disc is not None:
            low_modules.append(self.disc)
        self.opt = torch.optim.Adam(p(*low_modules), lr=c.lr)
        self.opt_context = (
            torch.optim.Adam(self.env_context.parameters(), lr=c.lr)
            if self.env_context is not None else None
        )
        self.opt_high = (
            torch.optim.Adam(self.high.parameters(), lr=c.lr)
            if self.high is not None else None
        )
        init_logit = math.log((c.beta_fixed / c.beta_max) / (1 - c.beta_fixed / c.beta_max))
        self.ctrl = (
            CuriosityController(c.h_dim + c.context_dim + 7, init_logit)
            if c.adaptive else None
        )
        self.opt_ctrl = (
            torch.optim.Adam(self.ctrl.parameters(), lr=3e-3)
            if self.ctrl is not None else None
        )
        self.post = BetaPosterior(seed)

        self.beta = c.beta_fixed if c.use_icm else 0.0
        self.int_std = None
        self.count_std = None
        self.icm_ema = None
        self.obs = None; self.need_skill = True; self.z = 0
        self.skill_start = np.zeros(2, np.float32); self.opt_step = 0
        self.ep_ret = 0.0
        self.context_history = deque(maxlen=16)
        self.memory_history = deque(maxlen=PPO_MEMORY_WINDOW - 1)
        self.r0_history = deque(
            maxlen=max(0, c.memory_window - 1)
        )
        self.rl2_history = deque(maxlen=max(0, c.memory_window - 1))
        self.previous_action = 0
        self.previous_reward = 0.0
        self.previous_status = 1.0
        self.skill_competence = {
            skill: {"attempts": 0, "competence": 0.0, "progress": 0.0}
            for skill in range(self.K)
        }
        self._episode_skill_history = []
        self.episode_history = deque(maxlen=100)
        self.episode_entropy = []
        self.episode_position_counts = {}
        self.observed_positions = set()
        self.return_history = deque(maxlen=20)
        self.detector = ChangeDetector()
        # controller state
        self.prev = None; self.baseline = 0.0; self.change_flag = 0.0
        self.prev_succ = 0.0; self.prev_acc = 0.0; self.unc = 1.0
        # continual learning state
        self.recent = deque(maxlen=6)
        self.ewc = []            # list of (fisher, theta_star)
        self.ewc_max_terms = 4
        self.replay = None
        self.total_steps = 0
        self.last_stats = {}
        self.last_discriminator_loss = 0.0
        self.last_policy_loss = 0.0
        self.last_value_loss = 0.0
        self.last_clip_fraction = 0.0
        self.last_explained_variance = 0.0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def T(x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype)

    def zoh(self, z):
        return F.one_hot(torch.as_tensor(z, dtype=torch.long), self.K).float()

    def disc_in(self, pos_next, start_pos):
        return torch.cat([pos_next, pos_next - start_pos], -1)

    def _context_pairs(self, history, current=None):
        pairs = np.zeros((16, self.obs_dim + self.nA), dtype=np.float32)
        transitions = list(history)
        if current is not None:
            transitions.append(current)
        transitions = transitions[-16:]
        for row, (obs, action) in enumerate(transitions, start=16 - len(transitions)):
            pairs[row, :len(obs)] = obs
            pairs[row, len(obs) + action] = 1.0
        return pairs

    def _memory_window(self, history, obs):
        if not (
            self.cfg.use_ppo_memory
            or self.cfg.use_rl2_memory
            or self.cfg.use_r0_backbone
        ):
            return None
        sequence = np.zeros((PPO_MEMORY_WINDOW, self.obs_dim), dtype=np.float32)
        values = list(history) + [np.asarray(obs, dtype=np.float32)]
        values = values[-PPO_MEMORY_WINDOW:]
        sequence[-len(values):] = values
        return sequence

    def _r0_window(self, history, obs):
        if not self.cfg.use_r0_backbone:
            return None
        width = self.cfg.memory_window
        sequence = np.zeros((width, self.obs_dim), dtype=np.float32)
        values = list(history) + [np.asarray(obs, dtype=np.float32)]
        values = values[-width:]
        sequence[-len(values):] = values
        return sequence

    def _rl2_window(self, obs):
        if not self.cfg.use_rl2_memory:
            return None
        width = self.cfg.memory_window
        feature_dim = self.obs_dim + self.nA + 2
        sequence = np.zeros((width, feature_dim), dtype=np.float32)
        transitions = list(self.rl2_history)
        if len(transitions) < width:
            transitions = transitions[-width:]
        else:
            transitions = transitions[-(width - 1):]

        row = width - len(transitions) - 1
        for feature in transitions:
            sequence[row, :self.obs_dim] = feature[:self.obs_dim]
            sequence[row, self.obs_dim:] = feature[self.obs_dim:]
            row += 1
        sequence[row, :self.obs_dim] = np.asarray(obs, dtype=np.float32)
        sequence[row, self.obs_dim + self.previous_action] = 1.0
        sequence[row, self.obs_dim + self.nA] = self.previous_reward
        sequence[row, self.obs_dim + self.nA + 1] = self.previous_status
        return sequence

    def _encode_observations(self, obs, memory_sequences=None):
        if not (
            self.cfg.use_ppo_memory
            or self.cfg.use_rl2_memory
            or self.cfg.use_r0_backbone
        ):
            return self.enc(obs)
        if memory_sequences is None:
            raise ValueError("PPO-trained memory requires observation windows")
        sequences = self.T(memory_sequences)
        if sequences.ndim == 2:
            sequences = sequences.unsqueeze(0)
        encoded = self.enc(sequences)
        return encoded[0] if obs.ndim == 1 else encoded

    def _current_memory_window(self, obs):
        if self.cfg.use_rl2_memory:
            return self._rl2_window(obs)
        if self.cfg.use_r0_backbone:
            return self._r0_window(self.r0_history, obs)
        if self.cfg.use_ppo_memory:
            return self._memory_window(self.memory_history, obs)
        return None

    def current_context(self):
        if self.env_context is None or not self.cfg.use_context_input:
            return torch.zeros(self.cfg.context_dim)
        if not self.context_history:
            return torch.zeros(self.cfg.context_dim)
        pairs = self.T(self._context_pairs(self.context_history)).unsqueeze(0)
        with torch.no_grad():
            return self.env_context(pairs)[0].detach()

    def reset_context(self):
        self.context_history.clear()

    def start_episode(self, obs, previous_action=0, previous_reward=0.0,
                      previous_status=0.0):
        self.obs = obs
        self.memory_history.clear()
        self.r0_history.clear()
        self.rl2_history.clear()
        self.previous_action = int(previous_action)
        self.previous_reward = float(previous_reward)
        self.previous_status = float(previous_status)
        self.need_skill = True
        self.ep_ret = 0.0
        self.episode_entropy.clear()
        self.episode_position_counts = {tuple(obs[:2].round(6)): 1}
        self.reset_context()
        self.observed_positions.add(tuple(obs[:2].round(6)))

    def observe_context_transition(self, obs, action):
        if self.env_context is None:
            return
        self.context_history.append((np.asarray(obs, dtype=np.float32).copy(), int(action)))

    def select_skill_eval(self, obs):
        with torch.no_grad():
            h = self._encode_observations(
                self.T(obs), self._current_memory_window(obs)
            )
            policy_state = torch.cat([h, self.current_context()])
            logits, _ = self.high(policy_state)
            return int(Categorical(logits=logits).sample())

    def act_eval(self, obs, z):
        with torch.no_grad():
            h = self._encode_observations(
                self.T(obs), self._current_memory_window(obs)
            )
            policy_state = torch.cat([h, self.current_context()])
            logits, _ = self.ac(policy_state, self.zoh(z))
            return int(Categorical(logits=logits).sample())

    def _select_curriculum_skill(self):
        if not self.cfg.use_competence_curriculum:
            return None
        untried = [
            skill for skill, stats in self.skill_competence.items()
            if stats["attempts"] == 0
        ]
        if untried:
            return int(self.rng.choice(untried))
        if self.rng.rand() < self.cfg.curriculum_epsilon:
            return int(self.rng.randint(self.K))
        return int(max(
            self.skill_competence,
            key=lambda skill: (
                abs(self.skill_competence[skill]["progress"]),
                self.skill_competence[skill]["attempts"],
            ),
        ))

    def _curriculum_bias(self, base_logits):
        if not self.cfg.use_competence_curriculum:
            return torch.zeros_like(base_logits)
        scores = []
        for skill in range(self.K):
            stats = self.skill_competence[skill]
            untried = 2.0 if stats["attempts"] == 0 else 0.0
            scores.append(
                untried + abs(float(stats["progress"]))
            )
        scores = torch.as_tensor(
            scores, dtype=base_logits.dtype, device=base_logits.device
        )
        preference_probs = torch.softmax(scores, dim=-1)
        epsilon = float(self.cfg.curriculum_epsilon)
        base_probs = torch.softmax(base_logits, dim=-1)
        adjusted_probs = (
            (1.0 - epsilon) * base_probs + epsilon * preference_probs
        )
        return torch.log(adjusted_probs.clamp_min(1e-8)) - torch.log(
            base_probs.clamp_min(1e-8)
        )

    def _update_skill_competence(self, skill, success):
        stats = self.skill_competence[skill]
        stats["attempts"] += 1
        alpha = 0.1
        new_competence = (
            (1.0 - alpha) * stats["competence"] + alpha * float(success)
        )
        stats["progress"] = new_competence - stats["competence"]
        stats["competence"] = new_competence

    def _skill_counts(self):
        counts = {str(k): 0 for k in range(self.K)}
        for episode_skill in getattr(self, "_episode_skill_history", []):
            counts[str(int(episode_skill))] += 1
        return counts

    # ------------------------------------------------------------------ rollout
    def _pick_skill(self, H):
        c, o = self.cfg, self.obs
        if c.use_hier:
            with torch.no_grad():
                h = self._encode_observations(
                    self.T(o), self._current_memory_window(o)
                )
                state = torch.cat([h, self.current_context()])
                logits, v = self.high(state)
                d = Categorical(logits=logits); z = d.sample()
            H["obs"].append(o); H["h"].append(state.detach()); H["z"].append(int(z))
            H["logp"].append(float(d.log_prob(z))); H["v"].append(float(v))
            H["terminated"].append(False)
            H["episode_end"].append(False)
            H["bootstrap_v"].append(None)
            self.cur_opt = len(H["obs"]) - 1
            if c.use_competence_curriculum:
                bias = self._curriculum_bias(logits.detach())
                curriculum_logits = logits + bias
                curriculum_distribution = Categorical(logits=curriculum_logits)
                z = curriculum_distribution.sample()
                H["logp"][-1] = float(
                    curriculum_distribution.log_prob(z).item()
                )
                H.setdefault("curriculum_bias", []).append(
                    bias.detach()
                )
            else:
                H.setdefault("curriculum_bias", []).append(
                    torch.zeros_like(logits)
                )
            self.z = int(z)
        elif c.use_diayn:
            curriculum_skill = self._select_curriculum_skill()
            self.z = (
                int(curriculum_skill)
                if curriculum_skill is not None
                else int(self.rng.randint(self.K))
            )
        else:
            self.z = 0
        self.skill_start = o[:2].copy(); self.opt_step = 0

    def collect(self, env, stop_at_limit=False, stop_at_episode_end=False):
        c = self.cfg
        B = {k: [] for k in [
            "obs", "nobs", "z", "a", "logp", "v", "r", "done", "truncated",
            "entropy", "low_done", "low_terminated", "bootstrap_v",
            "spos", "opt", "count_novelty", "ctx", "ctx_pairs",
            "memory_seq", "next_memory_seq",
        ]}
        H = {k: [] for k in [
            "obs", "h", "z", "logp", "v", "terminated", "episode_end",
            "bootstrap_v", "curriculum_bias",
        ]}
        eps_succ, eps_ret, eps_len = [], [], []
        episode_step_count = 0
        if self.obs is None:
            self.start_episode(env.reset())
        new_positions = 0
        while True:
            if self.need_skill:
                self._pick_skill(H); self.need_skill = False
            o = self.obs
            episode_step_count += 1
            memory_sequence = self._current_memory_window(o)
            with torch.no_grad():
                h = self._encode_observations(self.T(o), memory_sequence)
                context = self.current_context()
                state = torch.cat([h, context])
                logits, v = self.ac(state, self.zoh(self.z))
                d = Categorical(logits=logits); a = d.sample()
            no, r, done, info = env.step(int(a))
            self.opt_step += 1; self.total_steps += 1; self.ep_ret += r
            action_entropy = float(d.entropy())
            self.episode_entropy.append(action_entropy)
            context_sequence = self._context_pairs(
                self.context_history, (o, int(a))
            )
            self.observe_context_transition(o, int(a))
            if c.use_rl2_memory:
                old_status = self.previous_status
                rl2_feature = np.zeros(
                    (self.obs_dim + self.nA + 2,), dtype=np.float32
                )
                rl2_feature[:self.obs_dim] = np.asarray(o, dtype=np.float32)
                rl2_feature[
                    self.obs_dim + self.previous_action
                ] = 1.0
                rl2_feature[self.obs_dim + self.nA] = self.previous_reward
                rl2_feature[self.obs_dim + self.nA + 1] = old_status
                self.rl2_history.append(rl2_feature)
            else:
                next_memory_history = deque(
                    self.memory_history, maxlen=PPO_MEMORY_WINDOW - 1
                )
                next_memory_history.append(
                    np.asarray(o, dtype=np.float32).copy()
                )
            if c.use_rl2_memory:
                status = float(done or bool(info.get("truncated", False)))
                self.previous_action = int(a)
                self.previous_reward = float(r)
                self.previous_status = status
                next_memory_sequence = self._rl2_window(no)
            elif c.use_r0_backbone:
                next_memory_history = deque(
                    self.r0_history, maxlen=max(0, c.memory_window - 1)
                )
                next_memory_history.append(
                    np.asarray(o, dtype=np.float32).copy()
                )
                next_memory_sequence = self._r0_window(
                    next_memory_history, no
                )
            else:
                next_memory_sequence = (
                    self._memory_window(next_memory_history, no)
                    if (c.use_ppo_memory or c.use_r0_backbone) else None
                )
            with torch.no_grad():
                next_h = self._encode_observations(
                    self.T(no), next_memory_sequence
                )
                prediction_error = (
                    float(self.icm.intrinsic(h, next_h, torch.as_tensor(int(a))).item())
                    if c.use_icm else 0.0
                )
            opt_end = done or (c.use_hier and self.opt_step >= c.option_len)
            truncated = bool(info.get("truncated", False))
            bootstrap_v = None
            if truncated:
                with torch.no_grad():
                    next_context = self.current_context()
                    next_state = torch.cat([
                        self._encode_observations(self.T(no), next_memory_sequence),
                        next_context,
                    ])
                    bootstrap_v = float(
                        self.ac(next_state, self.zoh(self.z))[1]
                    )
                    if c.use_hier:
                        high_bootstrap = float(
                            self.high(next_state)[1]
                        )
                        while len(H["bootstrap_v"]) <= self.cur_opt:
                            H["bootstrap_v"].append(None)
                        H["bootstrap_v"][self.cur_opt] = high_bootstrap
            if c.use_hier and opt_end:
                while len(H["terminated"]) <= self.cur_opt:
                    H["terminated"].append(False)
                while len(H["episode_end"]) <= self.cur_opt:
                    H["episode_end"].append(False)
                H["terminated"][self.cur_opt] = bool(done and not truncated)
                H["episode_end"][self.cur_opt] = bool(done)
            next_position = tuple(no[:2].round(6))
            if next_position not in self.observed_positions:
                self.observed_positions.add(next_position)
                new_positions += 1
            self.episode_position_counts[next_position] = (
                self.episode_position_counts.get(next_position, 0) + 1
            )
            for k, val in zip(B.keys(), [
                o, no, self.z, int(a), float(d.log_prob(a)), float(v), r,
                float(done and not truncated), float(truncated), action_entropy,
                float(done or (c.use_hier and opt_end)),
                float(
                    (done and not truncated)
                    or (c.use_hier and self.opt_step >= c.option_len and not done)
                ),
                bootstrap_v, self.skill_start.copy(),
                getattr(self, "cur_opt", 0),
                1.0 / math.sqrt(self.episode_position_counts[next_position]),
                context.numpy().copy(), context_sequence,
                memory_sequence, next_memory_sequence,
            ]):
                B[k].append(val)
            if c.use_ppo_memory:
                self.memory_history.append(
                    np.asarray(o, dtype=np.float32).copy()
                )
            if c.use_r0_backbone:
                self.r0_history.append(
                    np.asarray(o, dtype=np.float32).copy()
                )
            if done:
                success = float(info["success"])
                eps_succ.append(success); eps_ret.append(self.ep_ret)
                eps_len.append(episode_step_count)
                episode_step_count = 0
                if c.use_competence_curriculum:
                    self._update_skill_competence(self.z, success)
                self._episode_skill_history.append(int(self.z))
                episode_entropy = float(np.mean(self.episode_entropy))
                self.episode_history.append(
                    (success, float(self.ep_ret), episode_entropy)
                )
                self.episode_entropy.clear()
                self.return_history.append(self.ep_ret)
                status = float(done or bool(info.get("truncated", False)))
                self.start_episode(
                    env.reset(),
                    previous_action=int(a),
                    previous_reward=float(r),
                    previous_status=status,
                )
            else:
                self.obs = no
                if opt_end:
                    self.need_skill = True
            recent_return = float(np.mean(self.return_history)) if self.return_history else None
            if c.use_icm and self.detector.update(prediction_error, recent_return):
                self._on_detected_change()
            if len(B["obs"]) >= c.n_steps and (
                stop_at_limit
                or (stop_at_episode_end and done)
                or (not stop_at_episode_end and (not c.use_hier or opt_end))
            ):
                break
        if c.use_hier:
            with torch.no_grad():
                state = torch.cat([
                    self._encode_observations(
                        self.T(self.obs), self._current_memory_window(self.obs)
                    ),
                    self.current_context(),
                ])
                H["last_v"] = float(self.high(state)[1])
        entropy = float(np.mean(B["entropy"])) if B["entropy"] else 0.0
        stats = dict(succ=float(np.mean(eps_succ)) if eps_succ else 0.0,
                     ret=float(np.mean(eps_ret)) if eps_ret else 0.0,
                     n_eps=len(eps_succ),
                     successes=int(sum(eps_succ)),
                     completed_episodes=len(eps_succ),
                     episode_length=(
                         float(np.mean(eps_len))
                         if eps_len else float(episode_step_count)
                     ),
                     new_cells=float(new_positions) / max(len(B["obs"]), 1),
                     action_entropy=entropy,
                     detector_z=self.detector.last_z,
                     detector_fires=len(self.detector.fire_steps))
        return B, H, stats

    # ------------------------------------------------------------------- update
    def update(self, B, H, stats):
        c = self.cfg
        obs, nobs = self.T(np.array(B["obs"])), self.T(np.array(B["nobs"]))
        ctx = self.T(np.array(B["ctx"]))
        ctx_pairs = self.T(np.array(B["ctx_pairs"]))
        memory_sequences = (
            self.T(np.array(B["memory_seq"]))
            if (c.use_ppo_memory or c.use_rl2_memory or c.use_r0_backbone) else None
        )
        next_memory_sequences = (
            self.T(np.array(B["next_memory_seq"]))
            if (c.use_ppo_memory or c.use_rl2_memory or c.use_r0_backbone) else None
        )
        a = self.T(B["a"], torch.long); z = self.T(B["z"], torch.long)
        old_logp = self.T(B["logp"]); r_ext = np.array(B["r"], np.float32)
        r_count = np.asarray(B["count_novelty"], dtype=np.float32)
        low_done = np.array(B["low_done"], np.float32); done = np.array(B["done"], np.float32)
        spos = self.T(np.array(B["spos"]))
        v_old = np.array(B["v"], np.float32)
        Tn = len(r_ext)

        with torch.no_grad():
            h = self._encode_observations(obs, memory_sequences)
            hn = self._encode_observations(nobs, next_memory_sequences)
            r_int_raw = self.icm.intrinsic(h, hn, a).numpy() if c.use_icm else np.zeros(Tn, np.float32)
            if c.use_diayn:
                din = self.disc_in(nobs[:, :2], spos)
                logq = F.log_softmax(self.disc(din), -1)
                r_div = (logq[torch.arange(Tn), z] + math.log(self.K)).numpy()
                disc_acc = float((logq.argmax(-1) == z).float().mean())
            else:
                din = None
                r_div = np.zeros(Tn, np.float32)
                disc_acc = 0.0
            last_state = torch.cat([
                self._encode_observations(
                    self.T(self.obs),
                    self._current_memory_window(self.obs),
                ),
                self.current_context(),
            ])
            last_v = float(self.ac(last_state, self.zoh(self.z))[1])

        bootstrap_values = B.get("bootstrap_v")
        if not bootstrap_values:
            bootstrap_values = [None] * Tn
        low_terminated = np.asarray(
            B.get("low_terminated", B["low_done"]), np.float32
        )
        context_loss = self._update_context(ctx_pairs, nobs)
        bs = float(r_int_raw.std()) + 1e-6
        self.int_std = bs if self.int_std is None else 0.9 * self.int_std + 0.1 * bs
        r_int = r_int_raw / self.int_std
        if c.use_count_novelty:
            count_scale = float(r_count.std()) + 1e-6
            self.count_std = count_scale if self.count_std is None else 0.9 * self.count_std + 0.1 * count_scale
            r_int = r_int + c.count_novelty_coef * r_count / self.count_std

        if c.use_icm and not c.adaptive:
            self._update_curiosity_schedule()

        # --- reward composition (this is where the curiosity coefficient beta_t acts)
        r_low = self._compose_low_reward(r_ext, r_int, r_div)
        adv, ret = gae(
            r_low, v_old, low_terminated, last_v,
            c.gamma, c.lam, bootstrap_values=bootstrap_values,
            episode_end=low_done,
        )
        advantage_std_pre_norm = float(adv.std())
        adv_t, ret_t, zoh = self.T(adv), self.T(ret), F.one_hot(z, self.K).float()
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        low_result = self._update_low(
            obs, nobs, ctx, a, z, zoh, old_logp, adv_t, ret_t, din,
            memory_sequences, next_memory_sequences,
        )
        if isinstance(low_result, tuple) and len(low_result) == 2:
            low_kl, low_entropy = low_result
        else:
            low_kl, low_entropy = 0.0, 0.0
        high_advantage_std_pre_norm = np.nan
        high_kl = 0.0
        if c.use_hier and len(H["obs"]) > 1:
            high_result = self._update_high(
                B, H, r_ext, r_int, H["last_v"]
            )
            if isinstance(high_result, tuple) and len(high_result) == 2:
                high_advantage_std_pre_norm, high_kl = high_result
            else:
                high_advantage_std_pre_norm = (
                    high_result if isinstance(high_result, float) else np.nan
                )

        self.recent.append(dict(
            obs=obs.clone(), ctx=ctx.clone(), z=z.clone(),
            H_obs=torch.stack(H["h"]).detach() if H["h"] else None,
            memory_seq=(
                memory_sequences.detach().clone()
                if memory_sequences is not None else None
            ),
        ))

        # --- adaptive coordination
        stats.update(icm=float(r_int_raw.mean()), count_novelty=float(r_count.mean()) if c.use_count_novelty else 0.0,
                     disc_acc=disc_acc, context_loss=context_loss,
                     advantage_std_pre_norm=advantage_std_pre_norm,
                     low_advantage_std_pre_norm=advantage_std_pre_norm,
                     high_advantage_std_pre_norm=high_advantage_std_pre_norm,
                     mean_external_reward=float(r_ext.mean()),
                     mean_intrinsic_reward=float(r_int.mean()),
                     mean_diversity_reward=float(r_div.mean()),
                     mean_curiosity_scaled_reward=float((self.beta * r_int).mean()),
                     mean_beta=float(self.beta),
                     icm_representation=c.icm_representation if c.use_icm else "off",
                     raw_icm_prediction_error=float(r_int_raw.mean()),
                     normalized_icm_reward=float(r_int.mean()),
                     beta_scaled_icm_reward=float((self.beta * r_int).mean()),
                     mean_abs_external_reward=float(np.abs(r_ext).mean()),
                     mean_abs_beta_scaled_icm=float(
                         np.abs(self.beta * r_int).mean()
                     ),
                     intrinsic_extrinsic_ratio=float(
                         np.abs(self.beta * r_int).mean()
                         / (np.abs(r_ext).mean() + 1e-8)
                     ),
                     diayn_reward=float(r_div.mean()),
                     total_training_reward=float(r_low.mean()),
                     low_ppo_approx_kl=float(low_kl),
                     high_ppo_approx_kl=float(high_kl),
                     low_policy_entropy=float(low_entropy),
                     discriminator_loss=float(self.last_discriminator_loss),
                     ppo_policy_loss=float(self.last_policy_loss),
                     ppo_value_loss=float(self.last_value_loss),
                     clip_fraction=float(self.last_clip_fraction),
                     explained_variance=float(self.last_explained_variance),
                     skill_counts=self._skill_counts(),
                     skill_competence={
                         str(k): float(v["competence"])
                         for k, v in self.skill_competence.items()
                     },
                     skill_progress={
                         str(k): float(v["progress"])
                         for k, v in self.skill_competence.items()
                     })
        controller_state = torch.cat([h[-1].detach(), ctx[-1].detach()])
        self._coordinate(stats, controller_state)
        stats.update(beta=self.beta, unc=self.unc)
        self.last_stats = dict(stats)
        return stats

    def _update_curiosity_schedule(self):
        c = self.cfg
        if c.curiosity_schedule == "linear_anneal":
            fraction = min(
                max(self.total_steps / max(c.curiosity_anneal_steps, 1), 0.0),
                1.0,
            )
            self.beta = c.beta_fixed * (1.0 - fraction) + c.beta_floor * fraction
        else:
            self.beta = c.beta_fixed
        self.beta = float(max(0.0, self.beta))

    def _compose_low_reward(self, r_ext, r_int, r_div):
        task_reward = self.cfg.low_ext_coef * r_ext if self.cfg.use_hier else r_ext
        return task_reward + self.beta * r_int + self.cfg.diayn_coef * r_div

    def _update_context(self, pairs, next_obs):
        if self.env_context is None:
            return 0.0
        c = self.cfg
        idx = np.arange(len(pairs))
        losses = []
        for _ in range(c.epochs):
            self.rng.shuffle(idx)
            for start in range(0, len(idx), c.minibatch):
                m = torch.as_tensor(idx[start:start + c.minibatch])
                context = self.env_context(pairs[m])
                prediction = self.env_context.predict_next(context)
                loss = F.mse_loss(prediction, next_obs[m])
                self.opt_context.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.env_context.parameters(), 0.5)
                self.opt_context.step()
                losses.append(float(loss.detach()))
        return float(np.mean(losses)) if losses else 0.0

    def _update_low(self, obs, nobs, ctx, a, z, zoh, old_logp, adv, ret, din,
                    memory_sequences=None, next_memory_sequences=None):
        c = self.cfg
        Tn, idx = len(obs), np.arange(len(obs))
        kl_values = []
        entropy_values = []
        policy_loss_values = []
        value_loss_values = []
        clip_fractions = []
        for _ in range(c.epochs):
            self.rng.shuffle(idx)
            for s in range(0, Tn, c.minibatch):
                m = torch.as_tensor(idx[s:s + c.minibatch])
                h = self._encode_observations(
                    obs[m],
                    memory_sequences[m] if memory_sequences is not None else None,
                )
                state = torch.cat([h, ctx[m].detach()], -1)
                logits, v = self.ac(state, zoh[m]); d = Categorical(logits=logits)
                ratio = (d.log_prob(a[m]) - old_logp[m]).exp()
                clip_fractions.append(float(
                    ((ratio.detach() - 1.0).abs() > c.clip).float().mean()
                ))
                kl_values.append(float(
                    (old_logp[m] - d.log_prob(a[m])).mean().detach()
                ))
                entropy_values.append(float(d.entropy().mean().detach()))
                pg = -torch.min(ratio * adv[m], ratio.clamp(1 - c.clip, 1 + c.clip) * adv[m]).mean()
                loss = pg + 0.5 * F.mse_loss(v, ret[m]) - c.ent_coef * d.entropy().mean()
                policy_loss_values.append(float(pg.detach()))
                value_loss_values.append(
                    float(F.mse_loss(v, ret[m]).detach())
                )
                hn = self._encode_observations(
                    nobs[m],
                    (
                        next_memory_sequences[m]
                        if next_memory_sequences is not None else None
                    ),
                )
                if c.use_icm:
                    if c.icm_representation == "isolated":
                        ih = self.icm.represent(h)
                        ihn = self.icm.represent(hn)
                        inv = F.cross_entropy(
                            self.icm.inverse(torch.cat([ih, ihn], -1)), a[m]
                        )
                        fwd = F.mse_loss(
                            self.icm.predict_next(ih.detach(), a[m]),
                            ihn.detach(),
                        )
                    else:
                        inv = F.cross_entropy(
                            self.icm.inverse(torch.cat([h, hn], -1)), a[m]
                        )
                        fwd = F.mse_loss(
                            self.icm.predict_next(h.detach(), a[m]),
                            hn.detach(),
                        )
                    loss = loss + 0.2 * inv + fwd
                if c.use_diayn:
                    diayn_loss = F.cross_entropy(self.disc(din[m]), z[m])
                    loss = loss + diayn_loss
                    self.last_discriminator_loss = float(diayn_loss.detach())
                loss = loss + self._ewc_penalty(("enc", "ac"))
                if self.replay is not None:
                    loss = loss + c.replay_coef * self._replay_loss_low()
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(self.enc.parameters()) + list(self.ac.parameters()), 0.5)
                self.opt.step()
        self.last_policy_loss = (
            float(np.mean(policy_loss_values)) if policy_loss_values else 0.0
        )
        self.last_value_loss = (
            float(np.mean(value_loss_values)) if value_loss_values else 0.0
        )
        self.last_clip_fraction = (
            float(np.mean(clip_fractions)) if clip_fractions else 0.0
        )
        with torch.no_grad():
            final_logits, final_values = self.ac(
                torch.cat([
                    self._encode_observations(
                        obs,
                        memory_sequences,
                    ),
                    ctx.detach(),
                ], -1),
                zoh,
            )
            predicted = final_values.detach().cpu().numpy()
            target = ret.detach().cpu().numpy()
            variance = float(np.var(target))
            self.last_explained_variance = (
                1.0 - float(np.var(target - predicted)) / variance
                if variance > 1e-12 else 0.0
            )
        return (
            float(np.mean(kl_values)) if kl_values else 0.0,
            float(np.mean(entropy_values)) if entropy_values else 0.0,
        )

    def _update_high(self, B, H, r_ext, r_int, last_v):
        c = self.cfg
        n_opt = len(H["obs"])
        opt = np.array(B["opt"])
        R = np.zeros(n_opt, np.float32)
        for i in range(n_opt):
            mk = opt == i
            R[i] = r_ext[mk].sum() + self.beta * r_int[mk].sum()
        v = np.array(H["v"], np.float32)
        adv, ret = gae(
            R, v, np.asarray(H["terminated"], np.float32), last_v,
            0.95, 0.9, bootstrap_values=H["bootstrap_v"],
            episode_end=np.asarray(H["episode_end"], np.float32),
        )
        advantage_std_pre_norm = float(adv.std())
        adv_t, ret_t = self.T(adv), self.T(ret)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        hh = torch.stack(H["h"]).detach()
        z = self.T(H["z"], torch.long); old = self.T(H["logp"])
        bias = (
            torch.stack(H["curriculum_bias"]).detach()
            if "curriculum_bias" in H and len(H["curriculum_bias"]) == n_opt
            else torch.zeros((n_opt, self.K), dtype=hh.dtype)
        )
        idx = np.arange(n_opt)
        kl_values = []
        for _ in range(c.epochs):
            self.rng.shuffle(idx)
            for s in range(0, n_opt, 64):
                m = torch.as_tensor(idx[s:s + 64])
                base_logits, vv = self.high(hh[m])
                logits = base_logits + bias[m]
                d = Categorical(logits=logits)
                ratio = (d.log_prob(z[m]) - old[m]).exp()
                kl_values.append(float(
                    (old[m] - d.log_prob(z[m])).mean().detach()
                ))
                pg = -torch.min(ratio * adv_t[m], ratio.clamp(1 - c.clip, 1 + c.clip) * adv_t[m]).mean()
                loss = pg + 0.5 * F.mse_loss(vv, ret_t[m]) - c.ent_coef * d.entropy().mean()
                loss = loss + self._ewc_penalty(("high",))
                if self.replay is not None and self.replay["Hobs"] is not None:
                    j = torch.randint(0, len(self.replay["Hobs"]), (32,))
                    lg, _ = self.high(self.replay["Hobs"][j].detach())
                    loss = loss + c.replay_coef * F.kl_div(F.log_softmax(lg, -1), self.replay["Hprobs"][j], reduction="batchmean")
                self.opt_high.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.high.parameters(), 0.5); self.opt_high.step()
        return (
            advantage_std_pre_norm,
            float(np.mean(kl_values)) if kl_values else 0.0,
        )

    # ------------------------------------------------- adaptive curiosity control
    def _coordinate(self, st, state):
        c = self.cfg
        if not c.adaptive:
            return
        self.icm_ema = st["icm"] if self.icm_ema is None else 0.95 * self.icm_ema + 0.05 * st["icm"]
        d_succ, d_acc = st["succ"] - self.prev_succ, st["disc_acc"] - self.prev_acc
        rm = d_succ + st["new_cells"] + 0.5 * d_acc          # meta-reward = learning progress
        st["meta_reward"] = rm
        if self.prev is not None:                            # REINFORCE on the previous decision
            f0, u0, scale0, b0 = self.prev
            mu, std = self.ctrl(f0)
            logp = Normal(mu, std * scale0).log_prob(u0)
            adv = float(np.clip(rm - self.baseline, -1, 1))
            loss = -adv * logp
            self.opt_ctrl.zero_grad(); loss.backward(); self.opt_ctrl.step()
            self.baseline = 0.9 * self.baseline + 0.1 * rm
            if c.use_mcmc:
                self.post.add(b0 / c.beta_max, rm)
        self.change_flag *= 0.8
        features = self.T([
            min(st["icm"] / (self.icm_ema + 1e-8), 3) / 3,
            float(np.clip(d_succ, -1, 1)), st["disc_acc"], d_acc,
            self.change_flag, min(st["new_cells"] * 3, 1.0),
            min(st["count_novelty"], 1.0),
        ])
        feat = torch.cat([state.detach(), features])
        scale = 1.0
        if c.use_mcmc:
            self.unc = self.post.uncertainty()
            scale = 1 + 2 * self.unc
        with torch.no_grad():
            mu, std = self.ctrl(feat)
            u = Normal(mu, std * scale).sample()
        self.beta = float(c.beta_max * torch.sigmoid(u))
        self.prev = (feat, u, scale, self.beta)
        self.prev_succ, self.prev_acc = st["succ"], st["disc_acc"]

    # -------------------------------------------------------- continual learning
    def _policy_params(self):
        modules = [("enc", self.enc), ("ac", self.ac)]
        if self.high is not None:
            modules.append(("high", self.high))
        return {f"{n}.{k}": p for n, m in modules
                for k, p in m.named_parameters()}

    def _ewc_penalty(self, modules):
        if not self.ewc:
            return 0.0
        params, pen = self._policy_params(), 0.0
        for fisher, star in self.ewc:
            for k, p in params.items():
                if k.split(".", 1)[0] not in modules:
                    continue
                pen = pen + (fisher[k] * (p - star[k]) ** 2).sum()
        return 0.5 * self.cfg.ewc_lambda * pen

    def _replay_loss_low(self):
        j = torch.randint(0, len(self.replay["obs"]), (128,))
        memory_sequences = self.replay.get("memory_seq")
        state = torch.cat([
            self._encode_observations(
                self.replay["obs"][j],
                memory_sequences[j] if memory_sequences is not None else None,
            ),
            self.replay["ctx"][j],
        ], -1)
        logits, _ = self.ac(state, self.replay["zoh"][j])
        return F.kl_div(F.log_softmax(logits, -1), self.replay["probs"][j], reduction="batchmean")

    def _on_detected_change(self):
        self.change_flag = 1.0
        if self.cfg.continual == "none" or not self.recent:
            return
        obs = torch.cat([r["obs"] for r in self.recent])
        ctx = torch.cat([r["ctx"] for r in self.recent])
        z = torch.cat([r["z"] for r in self.recent])
        memory_sequences = (
            torch.cat([r["memory_seq"] for r in self.recent])
            if (
                self.cfg.use_ppo_memory
                or self.cfg.use_rl2_memory
                or self.cfg.use_r0_backbone
            ) else None
        )
        Hs = [r["H_obs"] for r in self.recent if r["H_obs"] is not None]
        Hobs = torch.cat(Hs) if Hs else None
        if self.cfg.continual == "ewc":
            self._consolidate(
                obs, z, ctx, Hobs, memory_sequences=memory_sequences
            )
        if (
            self.cfg.continual == "replay"
            or getattr(self.cfg, "use_replay", False)
        ):
            j = torch.randperm(len(obs))[:3000]; obs, z = obs[j], z[j]
            ctx = ctx[j]
            if memory_sequences is not None:
                memory_sequences = memory_sequences[j]
            with torch.no_grad():
                state = torch.cat([
                    self._encode_observations(obs, memory_sequences), ctx
                ], -1)
                probs = F.softmax(self.ac(state, F.one_hot(z, self.K).float())[0], -1)
                Hp = F.softmax(self.high(Hobs)[0], -1) if Hobs is not None else None
            self.replay = dict(
                obs=obs, ctx=ctx, zoh=F.one_hot(z, self.K).float(),
                probs=probs, Hobs=Hobs, Hprobs=Hp,
                memory_seq=memory_sequences,
            )

    def _consolidate(self, obs, z, ctx, Hobs, n=200, memory_sequences=None):
        params = self._policy_params()
        fisher = {k: torch.zeros_like(p) for k, p in params.items()}
        for i in torch.randint(0, len(obs), (n,)).tolist():
            self.enc.zero_grad()
            self.ac.zero_grad()
            if self.high is not None:
                self.high.zero_grad()
            memory_sequence = (
                memory_sequences[i] if memory_sequences is not None else None
            )
            state = torch.cat([
                self._encode_observations(obs[i], memory_sequence), ctx[i]
            ], -1)
            lg, _ = self.ac(state, F.one_hot(z[i], self.K).float())
            d = Categorical(logits=lg); d.log_prob(d.sample()).backward()
            if Hobs is not None and self.cfg.use_hier:
                lh, _ = self.high(Hobs[i % len(Hobs)].detach())
                dh = Categorical(logits=lh); dh.log_prob(dh.sample()).backward()
            for k, p in params.items():
                if p.grad is not None:
                    fisher[k] += p.grad.detach() ** 2 / n
        mx = max(f.max() for f in fisher.values()) + 1e-12
        fisher = {k: f / mx for k, f in fisher.items()}
        self.ewc.append((fisher, {k: p.detach().clone() for k, p in params.items()}))
        if len(self.ewc) > self.ewc_max_terms:
            self.ewc.pop(0)
        for module in (self.enc, self.ac, self.high):
            if module is not None:
                module.zero_grad()

    # ---------------------------------------------------------------------- io
    def runtime_state_dict(self):
        return {
            "total_steps": int(self.total_steps),
            "beta": float(self.beta),
            "int_std": None if self.int_std is None else float(self.int_std),
            "count_std": None if self.count_std is None else float(self.count_std),
            "icm_ema": None if self.icm_ema is None else float(self.icm_ema),
            "memory_history": [
                np.asarray(item, dtype=np.float32).copy()
                for item in self.memory_history
            ],
            "r0_history": [
                np.asarray(item, dtype=np.float32).copy()
                for item in self.r0_history
            ],
            "rl2_history": [
                np.asarray(item, dtype=np.float32).copy()
                for item in self.rl2_history
            ],
            "previous_action": int(self.previous_action),
            "previous_reward": float(self.previous_reward),
            "previous_status": float(self.previous_status),
            "skill_competence": {
                int(k): dict(v) for k, v in self.skill_competence.items()
            },
            "episode_skill_history": list(self._episode_skill_history),
            "last_stats": dict(self.last_stats),
            "ewc": self.ewc,
            "replay": self.replay,
            "config": self.cfg,
        }

    def state_dict(self):
        names = ["enc", "ac", "clf"]
        for name in ("high", "icm", "disc", "ctrl"):
            if getattr(self, name) is not None:
                names.append(name)
        if self.env_context is not None:
            names.append("env_context")
        return {
            n: getattr(self, n).state_dict()
            for n in names
        }

    def load_state_dict(self, sd):
        required = {"enc", "ac", "clf"}
        for name in ("high", "icm", "disc", "ctrl"):
            if getattr(self, name) is not None:
                required.add(name)
        if self.env_context is not None:
            required.add("env_context")
        elif "env_context" in sd:
            raise ValueError("Checkpoint has an environment context encoder but this agent does not")
        missing = required - set(sd)
        if missing:
            raise ValueError(f"Checkpoint is missing required model states: {sorted(missing)}")
        for n in required:
            getattr(self, n).load_state_dict(sd[n])
