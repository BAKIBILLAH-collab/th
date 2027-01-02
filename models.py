"""All neural modules of the architecture (one class per box in the diagram)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque


class StateEncoder(nn.Module):
    """1. Perception: raw observation s_t -> representation h_t (MLP)."""
    def __init__(self, obs_dim, h_dim=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, h_dim), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class PPOTrainedMemory(nn.Module):
    """Encode a fixed window of raw observations with a PPO-trained GRU."""
    def __init__(self, obs_dim, h_dim=64):
        super().__init__()
        self.gru = nn.GRU(obs_dim, h_dim, batch_first=True)

    def forward(self, observations):
        if observations.ndim == 2:
            observations = observations.unsqueeze(0)
        output, _ = self.gru(observations)
        return output[:, -1]


class R0RecurrentBackbone(nn.Module):
    """Exact R0 16-observation recurrent backbone without RL2 extra inputs."""
    def __init__(self, obs_dim, h_dim=64, window=16):
        super().__init__()
        self.window = window
        self.gru = nn.GRU(obs_dim, h_dim, batch_first=True)

    def forward(self, observations):
        if observations.ndim == 2:
            observations = observations.unsqueeze(0)
        output, _ = self.gru(observations)
        return output[:, -1]


class RL2Memory(nn.Module):
    """RL2-style recurrent memory trained end-to-end by the PPO loss.

    Each timestep contains the observation, previous action, previous reward,
    and previous termination/truncation status.  The GRU therefore receives
    the task-conditioning signals used for within-task adaptation.
    """
    def __init__(self, obs_dim, n_actions, h_dim=64, window=16):
        super().__init__()
        self.window = window
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        input_dim = obs_dim + n_actions + 2
        self.gru = nn.GRU(input_dim, h_dim, batch_first=True)

    def forward(self, sequences):
        if sequences.ndim == 2:
            sequences = sequences.unsqueeze(0)
        output, _ = self.gru(sequences)
        return output[:, -1]


class EnvContextEncoder(nn.Module):
    """Infer environment context from recent observation/action pairs."""
    def __init__(self, obs_dim, n_actions, context_dim=32):
        super().__init__()
        self.context_dim = context_dim
        self.gru = nn.GRU(obs_dim + n_actions, context_dim, batch_first=True)
        self.next_obs = nn.Sequential(
            nn.Linear(context_dim, 128),
            nn.ReLU(),
            nn.Linear(128, obs_dim),
        )

    def forward(self, pairs):
        if pairs.ndim == 2:
            pairs = pairs.unsqueeze(0)
        if pairs.shape[1] == 0:
            return pairs.new_zeros((pairs.shape[0], self.context_dim))
        _, hidden = self.gru(pairs)
        return hidden[-1]

    def predict_next(self, context):
        return self.next_obs(context)


class RecurrentActorCritic(nn.Module):
    """Recurrent PPO baseline over a fixed window of raw observations."""
    def __init__(self, obs_dim, hidden_dim=64, n_actions=4):
        super().__init__()
        self.gru = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.pi = nn.Linear(hidden_dim, n_actions)
        self.v = nn.Linear(hidden_dim, 1)

    def forward(self, observations):
        if observations.ndim == 2:
            observations = observations.unsqueeze(0)
        output, _ = self.gru(observations)
        state = output[:, -1]
        return self.pi(state), self.v(state).squeeze(-1)


class ChangeDetector:
    """Detect persistent prediction-error anomalies, accelerated by return drops."""
    def __init__(self, min_history=20, z_threshold=3.0, return_drop=0.2,
                 cooldown=100, persistent_steps=3):
        self.errors = deque(maxlen=100)
        self.returns = deque(maxlen=100)
        self.min_history = min_history
        self.z_threshold = z_threshold
        self.return_drop = return_drop
        self.cooldown = cooldown
        self.persistent_steps = persistent_steps
        self.high_error_count = 0
        self.steps = 0
        self.last_fire_step = None
        self.fire_steps = []
        self.last_z = 0.0

    def update(self, prediction_error, recent_return=None):
        self.steps += 1
        if len(self.errors) >= self.min_history:
            mean = sum(self.errors) / len(self.errors)
            variance = sum((value - mean) ** 2 for value in self.errors) / len(self.errors)
            self.last_z = (prediction_error - mean) / max(variance ** 0.5, 1e-6)
        else:
            self.last_z = 0.0

        high_error = self.last_z >= self.z_threshold
        self.high_error_count = self.high_error_count + 1 if high_error else 0
        return_dropped = False
        if recent_return is not None and self.returns:
            baseline_return = sum(self.returns) / len(self.returns)
            return_dropped = baseline_return - recent_return >= self.return_drop
        cooldown_elapsed = (
            self.last_fire_step is None
            or self.steps - self.last_fire_step >= self.cooldown
        )
        fired = (
            cooldown_elapsed
            and high_error
            and (return_dropped or self.high_error_count >= self.persistent_steps)
        )
        if fired:
            self.last_fire_step = self.steps
            self.fire_steps.append(self.steps)
            self.high_error_count = 0

        self.errors.append(float(prediction_error))
        if recent_return is not None:
            self.returns.append(float(recent_return))
        return fired


class ScenarioClassifier(nn.Module):
    """2. Scenario analysis: C(h_t) -> P(scenario | h_t)."""
    def __init__(self, h_dim, n_scen=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h_dim, 64), nn.ReLU(), nn.Linear(64, n_scen))

    def forward(self, h):
        return self.net(h)


class ScenarioNet(nn.Module):
    """Raw obs -> scenario logits. This is the model SHAP explains (features = raw obs dims)."""
    def __init__(self, enc, clf):
        super().__init__()
        self.enc, self.clf = enc, clf

    def forward(self, x):
        return F.softmax(self.clf(self.enc(x)), -1)


class ActorCritic(nn.Module):
    """3A. PPO actor-critic, conditioned on skill z (one-hot)."""
    def __init__(self, h_dim, n_skills, n_actions, context_dim=32,
                 direct_input=False):
        super().__init__()
        if direct_input:
            self.trunk = nn.Identity()
            output_dim = h_dim
        else:
            self.trunk = nn.Sequential(nn.Linear(h_dim + context_dim + n_skills, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
            output_dim = 128
        self.pi, self.v = nn.Linear(output_dim, n_actions), nn.Linear(output_dim, 1)

    def forward(self, h, z_oh):
        x = h if isinstance(self.trunk, nn.Identity) else self.trunk(torch.cat([h, z_oh], -1))
        return self.pi(x), self.v(x).squeeze(-1)


class HighLevel(nn.Module):
    """6A. Options framework: high-level PPO policy that picks a skill every `option_len` steps."""
    def __init__(self, h_dim, n_skills, context_dim=32):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(h_dim + context_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.pi, self.v = nn.Linear(64, n_skills), nn.Linear(64, 1)

    def forward(self, h):
        x = self.trunk(h)
        return self.pi(x), self.v(x).squeeze(-1)


class ICM(nn.Module):
    """3B. Intrinsic Curiosity Module: inverse + forward model on h_t."""
    def __init__(self, h_dim, n_actions, representation="isolated"):
        super().__init__()
        self.n_actions = n_actions
        self.representation = representation
        self.feature = (
            nn.Sequential(
                nn.Linear(h_dim, h_dim),
                nn.ReLU(),
                nn.Linear(h_dim, h_dim),
            )
            if representation == "isolated" else None
        )
        self.inverse = nn.Sequential(nn.Linear(2 * h_dim, 64), nn.ReLU(), nn.Linear(64, n_actions))
        self.forward_m = nn.Sequential(nn.Linear(h_dim + n_actions, 64), nn.ReLU(), nn.Linear(64, h_dim))

    def represent(self, h):
        if self.feature is None:
            return h
        return self.feature(h.detach())

    def predict_next(self, h, a):
        return self.forward_m(torch.cat([h, F.one_hot(a, self.n_actions).float()], -1))

    def intrinsic(self, h, h_next, a):
        """r_int = 0.5 * || phi_hat(s') - phi(s') ||^2  (averaged over feature dim)."""
        if self.feature is not None:
            h = self.represent(h)
            h_next = self.represent(h_next)
        return 0.5 * ((self.predict_next(h, a) - h_next) ** 2).mean(-1)


class Discriminator(nn.Module):
    """5. DIAYN discriminator q(z | s'). Input = [pos', pos' - pos_at_skill_start]."""
    def __init__(self, in_dim, n_skills):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, n_skills))

    def forward(self, x):
        return self.net(x)


class CuriosityController(nn.Module):
    """3C. Adaptive curiosity controller: features -> Gaussian over a pre-sigmoid logit u.
    beta_t = beta_max * sigmoid(u). Trained by REINFORCE on a learning-progress meta-reward."""
    def __init__(self, in_dim, init_logit=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_logit)
        self.log_std = nn.Parameter(torch.tensor(-0.5))

    def forward(self, f):
        return self.net(f).squeeze(-1), self.log_std.clamp(-1.5, 0.5).exp()
