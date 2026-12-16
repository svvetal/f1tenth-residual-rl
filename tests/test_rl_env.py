import numpy as np
import pytest

from f1tenth_rl.rl import EnvConfig, FeatureBuilder, FeatureConfig, PolicyController, RacingEnv


@pytest.fixture(scope="module")
def env():
    e = RacingEnv(EnvConfig(tracks=("aut",), max_steps=60), seed=0)
    yield e
    e.close()


def test_spaces_and_reset(env):
    obs, info = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert info["track"] == "aut"


def test_zero_residual_is_pure_pursuit(env):
    """With a zero action, the residual env must send exactly the base command."""
    env.reset(options={"track": "aut", "s0": 5.0})
    for _ in range(20):
        base = env._base
        _, _r, term, _trunc, info = env.step(np.zeros(2))
        assert info["cmd"] == pytest.approx(base)
        assert not term


def test_truncates_at_max_steps(env):
    env.reset(options={"track": "aut", "s0": 0.0})
    for i in range(60):
        _, _, term, trunc, _ = env.step(np.zeros(2))
    assert trunc and not term


def test_progress_reward_positive_when_driving(env):
    env.reset(options={"track": "aut", "s0": 0.0})
    rewards = [env.step(np.zeros(2))[1] for _ in range(40)]
    assert np.mean(rewards[-10:]) > 0.3


def test_action_mapping_bounds():
    fr = FeatureBuilder(FeatureConfig(mode="residual"))
    steer, speed = fr.command(np.array([1.0, 1.0]), (0.39, 7.5))
    assert steer == pytest.approx(0.4) and speed == pytest.approx(8.0)  # clipped to limits
    fe = FeatureBuilder(FeatureConfig(mode="e2e"))
    assert fe.command(np.array([-1.0, -1.0]), None) == pytest.approx((-0.4, 1.0))
    assert fe.command(np.array([0.0, 1.0]), None) == pytest.approx((0.0, 8.0))


def test_e2e_obs_has_no_raceline():
    e = RacingEnv(EnvConfig(tracks=("aut",), features=FeatureConfig(mode="e2e")), seed=0)
    obs, _ = e.reset()
    assert obs.shape == (FeatureConfig().lidar_beams + 6,)
    e.close()


class _ZeroModel:
    def predict(self, obs, deterministic=True):
        return np.zeros((obs.shape[0], 2), dtype=np.float32), None


def test_policy_controller_matches_env(env):
    """PolicyController (test time) builds the same observation as the env (train time)."""
    obs_env, _ = env.reset(options={"track": "aut", "s0": 3.0})
    ctrl = PolicyController(_ZeroModel(), env.cfg.features)
    ctrl.reset(env.track)
    ctrl.act(env.state)
    obs_ctrl = ctrl.features.observe(env.state, ctrl.base.act(env.state), (0.0, 0.0))
    np.testing.assert_allclose(obs_env, obs_ctrl, atol=1e-6)


def test_scale_speed_residual():
    f = FeatureBuilder(FeatureConfig(mode="residual", speed_residual="scale"))
    assert f.command(np.array([0.0, 0.0]), (0.1, 5.0)) == pytest.approx((0.1, 5.0))
    assert f.command(np.array([0.0, -1.0]), (0.1, 5.0))[1] == pytest.approx(5.0 * np.exp(-0.45))
    assert f.command(np.array([0.0, 1.0]), (0.1, 7.0))[1] == pytest.approx(8.0)  # still capped
