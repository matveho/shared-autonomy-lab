"""Load the trained ACT/MLP ensemble and average overlapping action chunks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from observations import encode_state, flat_state, rotation


@dataclass
class ACTConfig:
    architecture: str = "act"
    observation_dim: int = 60  # 4 history states * 15 features
    action_dim: int = 6  # xyz linear and angular velocity
    chunk_size: int = 20
    hidden_dim: int = 256
    latent_dim: int = 32
    heads: int = 8
    layers: int = 3
    dropout: float = 0.1
    feature_profile: str = "task-axis-v4"
    history_steps: int = 4
    history_stride: int = 2
    action_target: str = "executed-hole-axis-v4"


class ACT(nn.Module):
    # build the selected action chunk predictor
    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config
        if c.architecture == "mlp":
            layers = []
            width = c.observation_dim
            for _ in range(c.layers):
                layers.extend([nn.Linear(width, c.hidden_dim), nn.GELU(), nn.Dropout(c.dropout)])
                width = c.hidden_dim
            self.mlp = nn.Sequential(*layers, nn.Linear(width, c.chunk_size * c.action_dim))
            return
        self.obs = nn.Linear(c.observation_dim, c.hidden_dim)
        self.latent = nn.Linear(c.latent_dim, c.hidden_dim)
        # condition the decoder on state and latent tokens
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                c.hidden_dim, c.heads, 4 * c.hidden_dim, c.dropout, batch_first=True
            ),
            c.layers,
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                c.hidden_dim, c.heads, 4 * c.hidden_dim, c.dropout, batch_first=True
            ),
            c.layers,
        )
        self.output = nn.Linear(c.hidden_dim, c.action_dim)
        # one learned query per future control step
        self.queries = nn.Parameter(torch.randn(1, c.chunk_size, c.hidden_dim) * 0.02)
        # sinusoidal positions for posterior and context tokens
        positions = torch.arange(c.chunk_size + 2)[:, None]
        frequencies = torch.exp(
            torch.arange(0, c.hidden_dim, 2) * (-np.log(10000.0) / c.hidden_dim)
        )
        pe = torch.zeros(c.chunk_size + 2, c.hidden_dim)
        pe[:, 0::2] = torch.sin(positions * frequencies)
        pe[:, 1::2] = torch.cos(positions * frequencies[: pe[:, 1::2].shape[1]])
        self.register_buffer("positions", pe[None])

    # observation history -> action chunk and kl loss
    def forward(self, observations):
        b = len(observations)
        if self.config.architecture == "mlp":
            return self.mlp(observations).reshape(b, self.config.chunk_size, self.config.action_dim), observations.new_zeros(())
        o = self.obs(observations)[:, None]
        kl = observations.new_zeros(())
        z = observations.new_zeros((b, self.config.latent_dim))
        memory = self.context(
            torch.cat([o, self.latent(z)[:, None]], dim=1) + self.positions[:, :2]
        )
        prediction = self.output(self.decoder(self.queries.expand(b, -1, -1), memory))
        return prediction, kl


class ACTPolicy:
    # restore model and normalization from a project checkpoint
    def __init__(self, checkpoint, device="cpu", temporal_decay=0.1):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Missing trained policy: {checkpoint}. See models/README.md.")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = ACTConfig(**saved["model_config"])
        self.stats = saved["normalization"]
        self.model = ACT(self.config).to(device)
        # These checkpoint tensors belong only to the training posterior.
        training_prefixes = ("action.", "posterior.", "latent_stats.")
        weights = {k: v for k, v in saved["model"].items()
                   if k != "cls" and not k.startswith(training_prefixes)}
        self.model.load_state_dict(weights, strict=True)
        self.model.eval()
        self.device = device
        self.decay = temporal_decay
        self.reset()

    # clear temporal history at trial boundaries
    def reset(self):
        self.history, self.states, self.t = [], [], 0
        self.last_stamp = None

    # observation -> action chunk in the robot base frame
    @torch.inference_mode()
    def chunk(self, observation):
        flat = flat_state(observation)
        stamp = (flat["step_index"], flat["timestamp"])
        # append each new state once and clear history after reset
        if self.last_stamp is not None and stamp[0] < self.last_stamp[0]:
            self.reset()
        if stamp != self.last_stamp:
            self.states.append(encode_state(observation))
            self.states = self.states[
                -((self.config.history_steps - 1) * self.config.history_stride + 1) :
            ]
            self.last_stamp = stamp
        indices = np.maximum(
            len(self.states)
            - 1
            - np.arange(self.config.history_steps - 1, -1, -1) * self.config.history_stride,
            0,
        )
        o = (
            (np.asarray(self.states)[indices] - self.stats["observation_mean"])
            / self.stats["observation_std"]
        ).ravel()
        prediction, _ = self.model(
            torch.as_tensor(o, dtype=torch.float32, device=self.device)[None]
        )
        # undo normalization and rotate twists back into the base frame
        actions = prediction[0].cpu().numpy() * self.stats["action_std"] + self.stats["action_mean"]
        frame = rotation(flat["hole_quat"])
        actions[:, :3] = actions[:, :3] @ frame.T
        actions[:, 3:] = actions[:, 3:] @ frame.T
        # discard roll about the peg axis after inference
        axis = rotation(flat["peg_quat"])[:, 2]
        actions[:, 3:] -= (actions[:, 3:] @ axis)[:, None] * axis
        return actions

    # combine overlapping chunks at the current control step
    def aggregate(self, chunk):
        self.history.append((self.t, chunk))
        self.history = [(t, c) for t, c in self.history if self.t - t < len(c)]
        # weight recent predictions more heavily
        weights = np.array([np.exp(-self.decay * (self.t - t)) for t, _ in self.history])
        actions = np.array([c[self.t - t] for t, c in self.history])
        self.t += 1
        return np.average(actions, axis=0, weights=weights)


class ACTEnsemble:
    # load independently trained policy members
    def __init__(self, checkpoints, device="cpu"):
        if not checkpoints:
            raise ValueError("At least one trained checkpoint is required")
        torch.set_num_threads(4)
        self.members = [ACTPolicy(p, device) for p in checkpoints]

    # clear history for all members
    def reset(self):
        for member in self.members:
            member.reset()

    # observation -> mean action and normalized disagreement
    def predict(self, observation):
        chunks = np.stack([m.chunk(observation) for m in self.members])
        flat = flat_state(observation)
        # rotate normalization scales into the base frame
        scales = []
        for member in self.members:
            scale = np.asarray(member.stats["action_std"])
            frame = rotation(flat["hole_quat"])
            scale = np.r_[np.sqrt(frame**2 @ scale[:3]**2), np.sqrt(frame**2 @ scale[3:]**2)]
            scales.append(scale)
        scale = np.maximum(np.mean(scales, axis=0), 1e-4)
        # normalize spread to compare translation and rotation
        disagreement = (chunks.std(0) / scale) ** 2
        # weight near term disagreement more heavily
        weights = np.exp(-0.1 * np.arange(chunks.shape[1]))
        weights /= weights.sum()
        translation = float(np.sqrt(np.sum(weights * disagreement[:, :3].mean(-1))))
        angular = float(np.sqrt(np.sum(weights * disagreement[:, 3:].mean(-1))))
        # temporally average each member before averaging across members
        near = np.stack([member.aggregate(chunk) for member, chunk in zip(self.members, chunks)])
        return dict(
            action=near.mean(0),
            uncertainty=float(np.hypot(translation, angular)),
            translation_disagreement=translation,
            rotation_disagreement=angular,
        )
