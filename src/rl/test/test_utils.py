"""Tests for the collection of training data."""

import torch

from config.rl import CollectorConfigSchema, ReplayBufferConfigSchema, RLAgentConfigSchema
from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms
from rl.agents import make_sac_agent
from rl.utils import collect_data, make_collector, make_replay_buffer

TICKERS = ["SXR8.DE", "EUNK.DE"]


def _make_env():
    return apply_transforms(create_env(SignalActionEnv, batch_size=2, tickers=TICKERS))


def test_collect_data_keeps_every_frame(tmp_path):
    """Two epochs of 3 batches store 6 batches, and each env's steps follow on without a
    gap between epochs."""
    torch.manual_seed(0)
    env = _make_env()
    _, actor = make_sac_agent(env, _make_env(), RLAgentConfigSchema(hidden_sizes=(8,)), "cpu")
    collector = make_collector(env, actor, CollectorConfigSchema(frames_per_batch=8))
    replay_buffer = make_replay_buffer(
        ReplayBufferConfigSchema(buffer_size=100), run_dir=str(tmp_path)
    )
    for _ in range(2):
        collect_data(collector, replay_buffer, num_steps_per_episode=3)

    assert len(replay_buffer) == 6 * 8
    # 2 envs, 24 steps each, starting from the reset; no episode ends this early
    step_counts = replay_buffer[:]["step_count"].flatten().sort().values
    torch.testing.assert_close(step_counts, torch.arange(24).repeat_interleave(2))
