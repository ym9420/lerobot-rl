import torch

from lerobot.rl.pi05_post_training import (
    PI05PostTrainingConfig,
    compute_pi05_post_training_loss,
    compute_rloo_advantages,
    compute_score_ppo_loss,
)


def test_compute_rloo_advantages():
    rewards = torch.tensor([1.0, 3.0, 2.0, 6.0])
    advantages = compute_rloo_advantages(rewards, rloo_batch_size=2)
    expected = torch.tensor([-2.0, 2.0, -4.0, 4.0])
    torch.testing.assert_close(advantages, expected)


def test_compute_score_ppo_loss_shapes():
    new_scores = torch.tensor([0.2, 0.1, -0.2])
    old_scores = torch.tensor([0.0, 0.0, 0.0])
    advantages = torch.tensor([1.0, -1.0, 0.5])
    loss, stats = compute_score_ppo_loss(new_scores, old_scores, advantages)
    assert loss.ndim == 0
    assert stats["ratio"].shape == advantages.shape


def test_compute_pi05_post_training_loss_uses_policy_scores():
    class DummyPolicy:
        def compute_action_scores(self, batch, actions, noise=None, time=None, reduction="none"):
            scores = -(actions.mean(dim=(1, 2)) + batch["bias"])
            if reduction == "none":
                return scores, {}
            if reduction == "mean":
                return scores.mean(), {}
            if reduction == "sum":
                return scores.sum(), {}
            raise ValueError(reduction)

    batch = {
        "action": torch.ones(4, 2, 3),
        "bias": torch.tensor([0.0, 0.5, 1.0, 1.5]),
    }
    cfg = PI05PostTrainingConfig(rloo_batch_size=2, normalize_advantage=False)
    rewards = torch.tensor([1.0, 3.0, 2.0, 6.0])
    loss, metrics = compute_pi05_post_training_loss(DummyPolicy(), batch, cfg, rewards=rewards)

    assert loss.ndim == 0
    assert set(metrics) == {"loss", "score_mean", "advantage_mean", "ratio_mean", "clipfrac", "approx_kl"}
