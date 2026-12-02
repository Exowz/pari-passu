"""Gymnasium contract and worker lifecycle tests against the real engine."""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pydantic import ValidationError

import ofrl.env.openfront as openfront
from ofrl.env.config import EnvConfig
from ofrl.env.features import ObservationArrays
from ofrl.env.openfront import OpenFrontEnv, make_vec_env
from ofrl.env.random_policy import masked_random_actions

# Process probes and kills (os.kill(pid, 0), os.killpg, SIGKILL) exist only on Unix.
unix_only = pytest.mark.skipif(sys.platform == "win32", reason="uses Unix process signals")
# Queues pass their lock to children with pass_fds, which Windows lacks, and tuning and
# evaluation runs are supported on macOS and Linux only.
runs_unix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="queue, tuning and evaluation runs need macOS or Linux"
)

PLAINS = EnvConfig(maps=["plains"], num_tribes=4, difficulty="Easy")
TIMEOUT = EnvConfig(maps=["plains"], num_tribes=4, difficulty="Easy", max_ticks=43)


def test_config_validation() -> None:
    for invalid in (
        {"maps": []},
        {"maps": [" "]},
        {"num_tribes": -1},
        {"num_nations": -1},
        {"difficulty": "unknown"},
        {"max_neighbors": 0},
        {"ticks_per_step": 0},
        {"max_ticks": 0},
        {"neighbor_order": "unknown"},
        {"seed": -1},
        {"reward_weights": {"win": float("inf")}},
    ):
        with pytest.raises(ValidationError):
            EnvConfig.model_validate(invalid)
    with pytest.raises(ValidationError):
        PLAINS.seed = 1


@pytest.mark.filterwarnings(
    r"ignore:.*Not able to test alternative render modes:UserWarning:gymnasium\.utils\.env_checker"
)
def test_gymnasium_contract() -> None:
    with OpenFrontEnv(PLAINS) as env:
        check_env(env)


@pytest.mark.slow
def test_observation_space_across_random_steps() -> None:
    rng = np.random.default_rng(8)
    config = EnvConfig(
        maps=["big_plains"],
        num_nations=4,
        num_tribes=11,
        difficulty="Easy",
        neighbor_order="shuffled",
    )
    with OpenFrontEnv(config) as env:
        obs, _ = env.reset()
        for _ in range(300):
            assert env.observation_space.contains(obs)
            batch: ObservationArrays = {key: value[None, ...] for key, value in obs.items()}
            obs, _, terminated, truncated, info = env.step(masked_random_actions(batch, rng)[0])
            assert env.observation_space.contains(obs)
            assert info["invalid_action"] is False
            ids = cast(tuple[str, ...], info["neighbor_ids"])
            assert len(ids) == obs["neighbor_mask"].sum()
            if terminated or truncated:
                assert "episode_stats" in info
                obs, _ = env.reset()
            else:
                assert "episode_stats" not in info


def test_invalid_action_is_used_as_noop() -> None:
    with OpenFrontEnv(PLAINS) as env:
        env.reset()
        _, _, _, _, info = env.step(np.array([1, PLAINS.max_neighbors, 2], dtype=np.int64))
        assert info["invalid_action"] is True
        action = cast(Mapping[str, object], info["last_action"])
        assert action["type"] == "noop"


def test_vector_same_step_autoreset_and_final_observation() -> None:
    rng = np.random.default_rng(2)
    env = make_vec_env(TIMEOUT, 2)
    try:
        assert env.shared_memory
        obs, _ = env.reset()
        completed = 0
        for _ in range(100):
            obs, _, terminated, truncated, info = env.step(masked_random_actions(obs, rng))
            assert env.observation_space.contains(obs)
            for i in np.flatnonzero(terminated | truncated):
                assert info["_final_obs"][i]
                final_obs = info["final_obs"][i]
                assert env.single_observation_space.contains(final_obs)
                final = info["final_info"]
                assert not final["invalid_action"][i]
                assert final["_episode_stats"][i]
                assert final["outcome"][i] in ("win", "loss", "timeout")
                assert obs["self"][i, 26] == 0  # Already the next game.
                if truncated[i]:
                    assert not terminated[i]
                    assert final["outcome"][i] == "timeout"
                    assert final_obs["self"][26] == 1
                    completed += 1
        assert completed >= 2
    finally:
        env.close()


def test_seeded_rollout_and_explicit_reseed() -> None:
    def rollout(seed: int) -> tuple[list[ObservationArrays], list[float]]:
        config = EnvConfig(
            maps=["plains", "big_plains"],
            num_tribes=4,
            difficulty="Easy",
            neighbor_order="arbitrary",
            max_ticks=25,
            seed=seed,
        )
        frames: list[ObservationArrays] = []
        rewards: list[float] = []
        with OpenFrontEnv(config, env_index=3) as env:
            rng = np.random.default_rng(12)
            obs, _ = env.reset()
            frames.append(obs)
            for _ in range(16):
                batch: ObservationArrays = {key: arr[None, ...] for key, arr in obs.items()}
                obs, reward, terminated, truncated, _ = env.step(
                    masked_random_actions(batch, rng)[0]
                )
                frames.append(obs)
                rewards.append(reward)
                if terminated or truncated:
                    obs, _ = env.reset()
                    frames.append(obs)
            first, _ = env.reset(seed=13)
            env.reset()
            repeated, _ = env.reset(seed=13)
            for key, array in first.items():
                np.testing.assert_array_equal(array, repeated[key])
        return frames, rewards

    first, rewards = rollout(10)
    same, same_rewards = rollout(10)
    different, different_rewards = rollout(11)
    assert rewards == same_rewards
    for lhs, rhs in zip(first, same, strict=True):
        for key, array in lhs.items():
            np.testing.assert_array_equal(array, rhs[key])
    assert not np.array_equal(first[0]["neighbors"], different[0]["neighbors"])
    assert rewards != different_rewards


def test_recordings_use_environment_index_and_game_number(tmp_path: Path) -> None:
    config = EnvConfig(maps=["plains"], num_tribes=4, record_dir=tmp_path / "replays")
    with OpenFrontEnv(config, env_index=3) as env:
        for _ in range(2):
            env.reset(seed=42)
    paths = sorted(tmp_path.glob("replays/*.jsonl"))
    assert [path.name for path in paths] == ["env-3-game-0.jsonl", "env-3-game-1.jsonl"]
    headers = [json.loads(path.read_text().splitlines()[0]) for path in paths]
    assert headers[0]["type"] == headers[1]["type"] == "header"
    assert headers[0]["seed"] == headers[1]["seed"]


class _PidOpenFrontEnv(OpenFrontEnv):
    @property
    def node_pid(self) -> int:
        assert self._bridge is not None
        return self._bridge._process.pid


def _process_exists(pid: int) -> bool:
    if sys.platform == "win32":
        # os.kill(pid, 0) would terminate the process on Windows, so ask the kernel instead.
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(condition: Callable[[], bool], timeout: float = 8) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.025)
    return True


@unix_only
@pytest.mark.parametrize("terminate", [False, True])
def test_vector_close_cleans_up_nodes(terminate: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openfront, "OpenFrontEnv", _PidOpenFrontEnv)
    env = make_vec_env(PLAINS, 2)
    try:
        env.reset()
        nodes = set(env.get_attr("node_pid"))
        assert len(nodes) == 2 and all(map(_process_exists, nodes))
    finally:
        env.close(terminate=terminate)
    assert _wait_until(lambda: not any(map(_process_exists, nodes)))


@unix_only
def test_worker_sigkill_closes_bridge_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openfront, "OpenFrontEnv", _PidOpenFrontEnv)
    env = make_vec_env(PLAINS, 1)
    try:
        env.reset()
        (node,) = env.get_attr("node_pid")
        assert _process_exists(node)
        (worker,) = env.processes
        worker.kill()
        worker.join(timeout=8)
        assert worker.exitcode == -signal.SIGKILL
        assert _wait_until(lambda: not _process_exists(node))
    finally:
        env.close(terminate=True)


@unix_only
def test_interrupted_learner_cleans_up_nodes(tmp_path: Path) -> None:
    # Separate session so the test can interrupt just the learner while workers
    # and their Node children remain alive long enough to verify cleanup.
    learner = tmp_path / "learner.py"
    ready = tmp_path / "workers.json"
    learner.write_text(
        """
import json
from pathlib import Path
from time import sleep

from ofrl.env.config import EnvConfig
import ofrl.env.openfront as openfront
from test_env import _PidOpenFrontEnv

if __name__ == "__main__":
    openfront.OpenFrontEnv = _PidOpenFrontEnv
    env = openfront.make_vec_env(EnvConfig(), 2)
    try:
        env.reset()
        Path("workers.tmp").write_text(json.dumps({
            "workers": [p.pid for p in env.processes],
            "nodes": env.get_attr("node_pid"),
        }))
        Path("workers.tmp").rename("workers.json")
        sleep(60)
    finally:
        env.close()
"""
    )
    with subprocess.Popen(
        [sys.executable, str(learner)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent)},
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            assert _wait_until(lambda: ready.exists() or process.poll() is not None)
            assert process.poll() is None, process.communicate()[0]
            pids: dict[str, list[int]] = json.loads(ready.read_text())
            nodes, workers = set(pids["nodes"]), set(pids["workers"])
            assert len(nodes) == 2 and all(map(_process_exists, nodes))
            process.send_signal(signal.SIGINT)
            output, _ = process.communicate(timeout=8)
            assert "KeyboardInterrupt" in output
            assert _wait_until(lambda: not any(map(_process_exists, nodes | workers)))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
