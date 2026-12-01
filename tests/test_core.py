import contextlib
import csv
import json
import typing
import unittest.mock

import gymnasium as gym
import numpy as np
import pydantic
import pydantic_settings
import pytest
import torch

from a2c import agent, model, transitions
from experiments import analyse, config, envs, runs, scores, train, utils

ENVIRONMENTS = typing.get_args(config.Environment.__value__)


class EndingEnv(gym.Env):
    """The final state differs from the reset state, exposing premature resets."""

    def __init__(self, terminated):
        self.terminated = terminated

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([7.0], dtype=np.float32), 1.0, self.terminated, not self.terminated, {}


class FixedAgent(agent.PolicyAgent):
    def actions(self, states, *, stochastic=True):
        return np.zeros(np.asarray(states).shape[0], dtype=np.int64)


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    """Redirect saved runs into a per-test temporary directory."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    return tmp_path


@pytest.mark.parametrize(("inputs", "outputs"), [(5, 3), (3, 5)], ids=["5-to-3", "3-to-5"])
def test_orthogonal_linear_initialization(inputs, outputs):
    layer = model.OrthogonalLinear(inputs, outputs, gain=0.5)
    weights = layer.weight.detach()
    gram = weights @ weights.T if outputs <= inputs else weights.T @ weights
    torch.testing.assert_close(gram, 0.25 * torch.eye(min(inputs, outputs)), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(layer.bias, torch.zeros(outputs))


def test_final_observation_survives_reset():
    generator = iter(
        transitions.GenerateTransitions([EndingEnv(True), EndingEnv(False)], FixedAgent(1, 2), 42)
    )
    first = next(generator)
    np.testing.assert_equal(first.next_states, [[7.0], [7.0]])
    np.testing.assert_equal(first.terminated, [True, False])
    np.testing.assert_equal(first.truncated, [False, True])
    np.testing.assert_equal(next(generator).states, [[0.0], [0.0]])


def test_only_termination_stops_bootstrapping():
    policy = agent.PolicyAgent(1, 2, gamma=0.5)
    with torch.no_grad():
        for parameter in policy.value_net.parameters():
            parameter.zero_()
        output = policy.value_net.ffl[-1]
        assert isinstance(output, torch.nn.Linear)
        assert output.bias is not None
        output.bias.fill_(4.0)
    targets = policy.compute_targets([[7.0], [7.0]], [1.0, 1.0], [True, False])
    torch.testing.assert_close(targets, torch.tensor([1.0, 3.0]))


def test_single_environment_update_stays_finite():
    policy = agent.PolicyAgent(1, 2)
    transition = next(iter(transitions.GenerateTransitions([EndingEnv(False)], policy, 42)))
    losses = policy.update(transition)
    assert all(np.isfinite(value) for value in losses.values())


@pytest.mark.parametrize(
    "values",
    [
        {"seed": -1},
        {"lr_value": 0},
        {"lr_policy": -1},
        {"gamma": 1.1},
        {"beta": -0.1},
        {"adam_eps": 0},
        {"device": "invalid"},
        {"total_steps": 0},
        {"max_episode_steps": 0},
        {"max_episode_steps": -1},
        {"env": ""},
        {"env": "Pendulum-v1"},
        {"env": "LunarLander-v2"},
        {"run_name": "../weights"},
        {"run_name": "/tmp/run"},
    ],
    ids=lambda values: ",".join(f"{key}={value!r}" for key, value in values.items()),
)
def test_invalid_config_and_path_names_are_rejected(values):
    with pytest.raises(pydantic.ValidationError):
        config.TrainConfig.model_validate({"run_name": "test"} | values)


@pytest.mark.parametrize("name", ENVIRONMENTS)
def test_supported_environments_have_expected_spaces(name):
    with envs.open(config.TrainConfig(run_name="spaces", env=name)) as env:
        assert isinstance(env.observation_space, gym.spaces.Box)
        assert len(env.observation_space.shape) == 1
        assert isinstance(env.action_space, gym.spaces.Discrete)
        assert env.action_space.start == 0


@pytest.mark.parametrize("name", ["FrozenLake-v1", "Taxi-v4"])
def test_discrete_observation_adapter_preserves_states_and_rewards(name):
    cfg = config.TrainConfig(run_name="one-hot", env=name)
    with contextlib.closing(gym.make(name)) as original, envs.open(cfg) as wrapped:
        assert isinstance(original.observation_space, gym.spaces.Discrete)
        one_hot = np.eye(original.observation_space.n, dtype=np.float32)
        state, _ = original.reset(seed=42)
        observation, _ = wrapped.reset(seed=42)
        assert observation.dtype == np.float32
        assert observation.shape == (original.observation_space.n,)
        np.testing.assert_equal(observation, one_hot[state])
        state, reward, terminated, truncated, _ = original.step(0)
        observation, actual_reward, actual_terminated, actual_truncated, _ = wrapped.step(0)
        np.testing.assert_equal(observation, one_hot[state])
        assert (actual_reward, actual_terminated, actual_truncated) == (
            reward,
            terminated,
            truncated,
        )


@pytest.mark.parametrize(
    ("name", "size", "limit"),
    [("FrozenLake-v1", 16, 100), ("Taxi-v4", 500, 200)],
    ids=["FrozenLake-v1", "Taxi-v4"],
)
@pytest.mark.usefixtures("runs_dir")
def test_discrete_runs_train_save_and_evaluate(monkeypatch, name, size, limit):
    monkeypatch.setattr(train, "N_ENVS", 2)
    cfg = config.TrainConfig(run_name=name.lower(), env=name, total_steps=4, device="cpu")
    run = train.train(cfg)
    loaded = runs.Run.load(run.run_name)
    assert loaded.observation_size == size
    report = analyse.evaluate(loaded.load_weights(), loaded, 1)
    assert report.env == name
    assert report.lengths[0] <= limit


def test_box_training_keeps_normal_starts():
    cfg = config.TrainConfig(run_name="box")
    with envs.open_many(cfg, count=1) as training, envs.open(cfg) as evaluation:
        for seed in range(5):
            actual, _ = training[0].reset(seed=seed)
            expected, _ = evaluation.reset(seed=seed)
            np.testing.assert_equal(actual, expected)


def test_exploring_starts_are_safe_and_only_used_for_training():
    cfg = config.TrainConfig(run_name="starts", env="CliffWalking-v1")
    with envs.open_many(cfg, count=1) as training, envs.open(cfg) as evaluation:
        starts = {int(training[0].reset(seed=seed)[0].argmax()) for seed in range(100)}
        assert len(starts) > 1
        assert starts.isdisjoint(range(37, 48))  # cliffs and terminal goal
        for seed in range(5):
            observation, _ = evaluation.reset(seed=seed)
            assert observation.argmax() == 36  # standard bottom-left start
        assert evaluation.spec is not None
        assert evaluation.spec.max_episode_steps == 200
        terminated, truncated = False, False
        for _ in range(200):
            _, _, terminated, truncated, _ = evaluation.step(3)  # stay at the left wall
        assert not terminated
        assert truncated


@pytest.mark.usefixtures("runs_dir")
def test_optimizer_settings_round_trip():
    cfg = config.TrainConfig(run_name="optimizer", adam_eps=1e-5)
    policy = agent.PolicyAgent(2, 3, adam_eps=cfg.adam_eps)
    run = runs.Run.create(cfg, policy, 64)
    run.save_weights(policy)
    loaded = runs.Run.load(run.run_name).load_weights()
    torch.testing.assert_close(policy.policy_net.state_dict(), loaded.policy_net.state_dict())
    torch.testing.assert_close(policy.value_net.state_dict(), loaded.value_net.state_dict())
    assert loaded.optimizer_policy.param_groups[0]["eps"] == 1e-5


@pytest.mark.parametrize("name", ENVIRONMENTS)
def test_scaling_handles_all_supported_spaces(name):
    raw_cfg = config.TrainConfig(run_name="raw", env=name)
    scaled_cfg = config.TrainConfig(run_name="scaled", env=name, scale_observations=True)
    with envs.open(raw_cfg) as original, envs.open(scaled_cfg) as scaled:
        raw, _ = original.reset(seed=42)
        actual, _ = scaled.reset(seed=42)
        space = original.observation_space
        assert isinstance(space, gym.spaces.Box)
        bounded = np.isfinite(space.low) & np.isfinite(space.high)
        low, high = space.low[bounded], space.high[bounded]
        expected = raw.copy()
        expected[bounded] = 2 * (raw[bounded] - low) / (high - low) - 1
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        np.testing.assert_equal(actual[~bounded], raw[~bounded])
        assert np.all(np.isfinite(actual))
        assert actual.dtype == np.float32
        assert scaled.observation_space.contains(actual)
        assert scaled.spec is not None and original.spec is not None
        assert scaled.spec.max_episode_steps == original.spec.max_episode_steps


def test_environment_closes_when_wrapper_setup_fails():
    env = gym.make("CartPole-v1")
    cfg = config.TrainConfig(run_name="cleanup", scale_observations=True)
    with (
        unittest.mock.patch.object(gym, "make", return_value=env),
        unittest.mock.patch.object(env, "close", wraps=env.close) as close,
        unittest.mock.patch.object(
            gym.wrappers, "RescaleObservation", side_effect=RuntimeError("wrapper failed")
        ),
    ):
        with pytest.raises(RuntimeError, match="wrapper failed"), envs.open(cfg):
            pytest.fail("Wrapper creation should fail before yielding")
        close.assert_called_once()


@pytest.mark.parametrize("creation_fails", [True, False], ids=["creation-fails", "body-fails"])
def test_environment_batch_closes_after_partial_creation_or_body_failure(creation_fails):
    cfg = config.TrainConfig(run_name="cleanup")
    first, second = gym.make(cfg.env), gym.make(cfg.env)
    with (
        unittest.mock.patch.object(first, "close", wraps=first.close) as close_first,
        unittest.mock.patch.object(second, "close", wraps=second.close) as close_second,
        unittest.mock.patch.object(
            gym, "make", side_effect=[first, second, RuntimeError("creation failed")]
        ),
    ):
        with pytest.raises(RuntimeError), envs.open_many(cfg, count=3 if creation_fails else 2):
            raise RuntimeError("body failed")
        close_first.assert_called_once()
        close_second.assert_called_once()


@pytest.mark.usefixtures("runs_dir")
def test_analysis_restores_scaling_but_not_training_limit(monkeypatch):
    class CapturingAgent(agent.PolicyAgent):
        def __init__(self):
            super().__init__(2, 3)
            self.states = []

        def actions(self, states, *, stochastic=False):
            self.states.append(np.asarray(states))
            return np.zeros(np.asarray(states).shape[0], dtype=np.int64)

    monkeypatch.setattr(train, "N_ENVS", 1)
    cfg = config.TrainConfig(
        run_name="scaled",
        env="MountainCar-v0",
        total_steps=6,
        scale_observations=True,
        max_episode_steps=3,
        device="cpu",
    )
    run = train.train(cfg)
    with (run.path / "metrics.csv").open() as file:
        assert [int(row["episode_length"]) for row in csv.DictReader(file)] == [3, 3]
    run = runs.Run.load(run.run_name)
    assert run.settings.scale_observations
    assert run.settings.max_episode_steps == 3
    policy = CapturingAgent()
    report = analyse.evaluate(policy, run, 1)
    assert report.lengths == [200]
    with envs.open(cfg) as env:
        expected, _ = env.reset(seed=scores.EVALUATION_SEED)
    np.testing.assert_equal(policy.states[0], [expected])


@pytest.mark.usefixtures("runs_dir")
def test_run_name_cannot_overwrite_existing_run():
    cfg = config.TrainConfig(run_name="test-run")
    policy = agent.PolicyAgent(4, 2)
    run = runs.Run.create(cfg, policy, n_envs=1)
    previous = (run.path / "run.json").read_bytes()
    with pytest.raises(FileExistsError):
        runs.Run.create(cfg, policy, n_envs=1)
    assert (run.path / "run.json").read_bytes() == previous


@pytest.mark.usefixtures("runs_dir")
def test_analysis_uses_run_name_and_saved_environment():
    make_env = gym.make

    def make_short_env(name: str, **kwargs: typing.Any) -> gym.Env:
        kwargs["max_episode_steps"] = 3
        return make_env(name, **kwargs)

    with unittest.mock.patch.object(gym, "make", side_effect=make_short_env):
        cfg = config.TrainConfig(run_name="saved-run", env="MountainCar-v0")
        policy = agent.PolicyAgent(2, 3)
        run = runs.Run.create(cfg, policy, n_envs=1)
        run.save_weights(policy)
        options = pydantic_settings.CliApp.run(
            config.AnalyseConfig, cli_args=["--run-name", "saved-run", "--episodes", "2"]
        )
        report = analyse.analyse(options)
        assert report.env == "MountainCar-v0"
        assert report.lengths == [3, 3]
        for name in ("evaluation.json", "training.png"):
            assert (cfg.run_dir / "analysis" / name).exists()


@pytest.mark.parametrize(
    ("record", "watch"),
    [(True, False), (False, True), (True, True)],
    ids=["record", "watch", "record-and-watch"],
)
@pytest.mark.usefixtures("runs_dir")
def test_record_and_watch_share_one_episode(record, watch):
    policy = agent.PolicyAgent(4, 2)
    run = runs.Run.create(
        config.TrainConfig(run_name="demo", scale_observations=True, max_episode_steps=1),
        policy,
        n_envs=1,
    )
    output = run.path / f"demo-{record}-{watch}"
    output.mkdir()
    env = gym.make("CartPole-v1", render_mode="rgb_array", max_episode_steps=3)
    with (
        unittest.mock.patch.object(gym, "make", return_value=env) as make,
        unittest.mock.patch.object(env, "reset", wraps=env.reset) as reset,
        unittest.mock.patch.object(env, "step", wraps=env.step) as step,
        unittest.mock.patch.object(analyse, "episode", wraps=analyse.episode) as rollout,
        unittest.mock.patch.object(
            gym.wrappers.HumanRendering, "_render_frame", autospec=True
        ) as display,
    ):
        analyse.demo_episode(policy, run, output, record=record, watch=watch)
        make.assert_called_once()
        reset.assert_called_once()
        assert reset.call_args.kwargs["seed"] == scores.EVALUATION_SEED
        assert step.call_count == 3
        rollout.assert_called_once()
        assert display.call_count == (4 if watch else 0)
        wrapper = rollout.call_args.args[1]
        if watch:
            assert isinstance(wrapper, gym.wrappers.HumanRendering)
            wrapper = wrapper.env
        if record:
            assert isinstance(wrapper, gym.wrappers.RecordVideo)
            assert (output / "episode.mp4").stat().st_size > 0
        else:
            assert not (output / "episode.mp4").exists()
        assert isinstance(wrapper.env if record else wrapper, gym.wrappers.RescaleObservation)


@pytest.mark.usefixtures("runs_dir")
def test_training_saves_overridden_hyperparameters(monkeypatch):
    make_env = gym.make

    def make_short_env(name: str, **kwargs: typing.Any) -> gym.Env:
        kwargs["max_episode_steps"] = 1
        return make_env(name, **kwargs)

    save_weights = runs.Run.save_weights
    monkeypatch.setattr(train, "N_ENVS", 1)
    with (
        unittest.mock.patch.object(
            runs.Run, "save_weights", autospec=True, side_effect=save_weights
        ) as save,
        unittest.mock.patch.object(gym, "make", side_effect=make_short_env),
    ):
        cfg = pydantic_settings.CliApp.run(
            config.TrainConfig,
            cli_args=[
                "--run-name",
                "configured",
                "--total-steps",
                "3",
                "--device",
                "cpu",
                "--lr-value",
                "0.0002",
                "--lr-policy",
                "0.0003",
                "--gamma",
                "0.95",
                "--beta",
                "0.02",
            ],
        )
        run = train.train(cfg)
        save.assert_called_once()
        saved = runs.Run.load(cfg.run_name)
        policy = saved.load_weights()
        assert saved.observation_size == 4
        for name in ("lr_value", "lr_policy", "gamma", "beta"):
            assert getattr(saved.settings, name) == getattr(cfg, name)
        assert policy.optimizer_value.param_groups[0]["lr"] == cfg.lr_value
        assert policy.optimizer_policy.param_groups[0]["lr"] == cfg.lr_policy
        manifest = json.loads((run.path / "run.json").read_text())
        assert "device" not in manifest["settings"]
        assert "device" not in manifest
        assert "packages" not in manifest


@pytest.mark.usefixtures("runs_dir")
def test_final_weights_round_trip():
    cfg = config.TrainConfig(run_name="final")
    policy = agent.PolicyAgent(4, 2)
    run = runs.Run.create(cfg, policy, n_envs=1)
    run.save_weights(policy)
    loaded = runs.Run.load("final").load_weights()
    torch.testing.assert_close(loaded.policy_net.state_dict(), policy.policy_net.state_dict())
    torch.testing.assert_close(loaded.value_net.state_dict(), policy.value_net.state_dict())
    assert list(run.path.rglob("*.pt")) == [run.path / "weights.pt"]


def test_scorecard_uses_only_selected_runs_and_explicit_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    cases: list[tuple[str, config.Environment, list[float]]] = [
        ("cart", "CartPole-v1", [500.0, 500.0]),
        ("acro", "Acrobot-v1", [-90.0, -80.0]),
        ("cliff", "CliffWalking-v1", [-13.0, -13.0]),
        ("unselected", "MountainCar-v0", [-200.0, -200.0]),
    ]
    for name, env, returns in cases:
        run = runs.Run.create(
            config.TrainConfig(run_name=name, env=env), agent.PolicyAgent(4, 2), 64
        )
        analysis = run.path / "analysis"
        analysis.mkdir()
        report = scores.Evaluation(
            run_name=name, env=env, seeds=[1000, 1001], returns=returns, lengths=[1, 1]
        )
        (analysis / "evaluation.json").write_text(report.model_dump_json())
    output = tmp_path / "published"
    path = scores.write_scores(["cart", "acro", "cliff"], output)
    text = path.read_text()
    assert "| CartPole-v1 | 475 | 500.00 ± 0.00 | ✓ |" in text
    assert "| Acrobot-v1 | -100 | -85.00 ± 5.00 | ✓ |" in text
    assert "| CliffWalking-v1 | -13 | -13.00 ± 0.00 | ✓ |" in text
    assert "no official threshold" in text
    assert "MountainCar" not in text
    assert {path.name for path in output.iterdir()} == {"scores.md"}
    previous = path.read_bytes()
    evaluation_path = config.RUNS_DIR / "cart" / "analysis" / "evaluation.json"
    report = scores.Evaluation.model_validate_json(evaluation_path.read_text())
    bad = report.model_copy(update={"run_name": "wrong"})
    evaluation_path.write_text(bad.model_dump_json())
    with pytest.raises(ValueError):
        scores.write_scores(["cart"], output)
    assert path.read_bytes() == previous


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"seeds": [], "returns": [], "lengths": []}, id="empty"),
        pytest.param({"lengths": [1]}, id="length-mismatch"),
        pytest.param({"returns": [float("nan"), 1.0]}, id="nan-return"),
        pytest.param({"returns": [float("inf"), 1.0]}, id="inf-return"),
        pytest.param({"seeds": [1000, 1002]}, id="unexpected-seeds"),
    ],
)
def test_evaluation_rejects_incomplete_or_invalid_results(changes):
    valid = {
        "run_name": "test",
        "env": "CartPole-v1",
        "seeds": [1000, 1001],
        "returns": [1.0, 2.0],
        "lengths": [1, 2],
    }
    with pytest.raises(pydantic.ValidationError):
        scores.Evaluation.model_validate(valid | changes)


def test_device_resolution():
    with unittest.mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert utils.choose_device("auto") == "cpu"
        assert utils.choose_device("cpu") == "cpu"
        with pytest.raises(ValueError):
            utils.choose_device("cuda")
    with unittest.mock.patch.object(torch.cuda, "is_available", return_value=True):
        assert utils.choose_device("auto") == "cuda"
    with (
        unittest.mock.patch.object(torch.backends.mps, "is_available", return_value=False),
        pytest.raises(ValueError),
    ):
        utils.choose_device("mps")
