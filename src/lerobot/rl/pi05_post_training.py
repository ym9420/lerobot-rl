from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

import torch
from torch import Tensor


class PI05PostTrainingBatch(TypedDict, total=False):
    """Minimal batch contract for pi0.5 post-training."""

    action: Tensor
    reward: Tensor
    advantage: Tensor
    old_score: Tensor
    rollout_id: Tensor
    task: list[str]


@dataclass
class PI05PostTrainingConfig:
    """Minimal config for score-based pi0.5 post-training."""

    rloo_batch_size: int = 4
    score_temperature: float = 1.0
    ppo_clip_range: float = 0.2
    ppo_clip_high: float = 0.2
    normalize_advantage: bool = True


def compute_rloo_advantages(rewards: Tensor, rloo_batch_size: int) -> Tensor:
    """Compute leave-one-out advantages over grouped rollout rewards."""
    if rewards.ndim != 1:
        raise ValueError(f"Expected 1-D rewards, got shape {tuple(rewards.shape)}")
    if rloo_batch_size < 2:
        raise ValueError("rloo_batch_size must be at least 2")
    if rewards.numel() % rloo_batch_size != 0:
        raise ValueError(
            f"Reward count {rewards.numel()} is not divisible by rloo_batch_size {rloo_batch_size}"
        )

    grouped_rewards = rewards.view(-1, rloo_batch_size)
    baseline = (grouped_rewards.sum(dim=1, keepdim=True) - grouped_rewards) / (rloo_batch_size - 1)
    return (grouped_rewards - baseline).reshape(-1)


def normalize_advantages(advantages: Tensor, eps: float = 1e-6) -> Tensor:
    """Normalize advantages to stabilize score-ratio updates."""
    if advantages.numel() <= 1:
        return advantages
    return (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(eps)


def compute_score_ppo_loss(
    new_scores: Tensor,
    old_scores: Tensor,
    advantages: Tensor,
    clip_range: float = 0.2,
    clip_high: float = 0.2,
    score_temperature: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute a PPO-style clipped objective using pi0.5 score surrogates."""
    if score_temperature <= 0:
        raise ValueError("score_temperature must be positive")

    if new_scores.shape != old_scores.shape or new_scores.shape != advantages.shape:
        raise ValueError(
            "new_scores, old_scores, and advantages must share the same shape, got "
            f"{tuple(new_scores.shape)}, {tuple(old_scores.shape)}, {tuple(advantages.shape)}"
        )

    scaled_delta = (new_scores - old_scores) / score_temperature
    ratio = scaled_delta.exp()
    unclipped = -advantages * ratio
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_high)
    clipped = -advantages * clipped_ratio
    loss_terms = torch.maximum(unclipped, clipped)
    loss = loss_terms.mean()

    stats = {
        "ratio": ratio.detach(),
        "clipfrac": (clipped > unclipped).float().mean().detach(),
        "approx_kl": (old_scores - new_scores).mean().detach(),
        "loss_terms": loss_terms.detach(),
    }
    return loss, stats


def prepare_post_training_batch(
    batch: dict[str, Any],
    rewards: Tensor | None = None,
    old_scores: Tensor | None = None,
    advantages: Tensor | None = None,
) -> PI05PostTrainingBatch:
    """Extract only the fields needed for a pi0.5 RL/post-training update."""
    if "action" not in batch:
        raise KeyError("Expected `action` in batch")

    post_training_batch: PI05PostTrainingBatch = {"action": batch["action"]}

    if rewards is not None:
        post_training_batch["reward"] = rewards
    if old_scores is not None:
        post_training_batch["old_score"] = old_scores
    if advantages is not None:
        post_training_batch["advantage"] = advantages
    if "task" in batch:
        post_training_batch["task"] = batch["task"]

    return post_training_batch


def compute_pi05_post_training_loss(
    policy,
    batch: dict[str, Any],
    cfg: PI05PostTrainingConfig,
    rewards: Tensor | None = None,
    old_scores: Tensor | None = None,
    advantages: Tensor | None = None,
    score_noise: Tensor | None = None,
    score_time: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Compute one score-based post-training loss for pi0.5."""
    if advantages is None:
        if rewards is None:
            raise ValueError("Either `advantages` or `rewards` must be provided")
        advantages = compute_rloo_advantages(rewards, cfg.rloo_batch_size)

    if cfg.normalize_advantage:
        advantages = normalize_advantages(advantages)

    if old_scores is None:
        with torch.no_grad():
            old_scores, _ = policy.compute_action_scores(
                batch,
                batch["action"],
                noise=score_noise,
                time=score_time,
                reduction="none",
            )

    new_scores, _ = policy.compute_action_scores(
        batch,
        batch["action"],
        noise=score_noise,
        time=score_time,
        reduction="none",
    )

    loss, stats = compute_score_ppo_loss(
        new_scores=new_scores,
        old_scores=old_scores,
        advantages=advantages,
        clip_range=cfg.ppo_clip_range,
        clip_high=cfg.ppo_clip_high,
        score_temperature=cfg.score_temperature,
    )

    metrics = {
        "loss": float(loss.detach().cpu().item()),
        "score_mean": float(new_scores.detach().mean().cpu().item()),
        "advantage_mean": float(advantages.detach().mean().cpu().item()),
        "ratio_mean": float(stats["ratio"].mean().cpu().item()),
        "clipfrac": float(stats["clipfrac"].cpu().item()),
        "approx_kl": float(stats["approx_kl"].cpu().item()),
    }
    return loss, metrics
