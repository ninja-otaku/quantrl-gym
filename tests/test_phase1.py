"""Phase 1 tests for quantrl-gym."""
import warnings

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from quantrl_gym import LOBSimulator, MultiAssetEnv, NQFuturesEnv, SPYIntradayEnv


def test_nq_futures_reset_step():
    env = NQFuturesEnv()
    obs, info = env.reset()
    assert obs is not None
    assert "ohlcv" in obs
    assert obs["ohlcv"].shape == (20, 5)
    obs2, reward, term, trunc, info2 = env.step(0)
    assert obs2 is not None
    assert isinstance(reward, float)
    assert isinstance(term, bool)
    assert isinstance(trunc, bool)
    env.close()


def test_spy_intraday_force_flat():
    """At step 390, action should be forced to FLAT (1)."""
    env = SPYIntradayEnv(n_days=2, seed=42)
    obs, info = env.reset()
    # Run 389 steps (step indices 0..388 => day bar 0..388)
    for _ in range(389):
        obs, reward, term, trunc, info = env.step(0)  # try LONG
        if term or trunc:
            break
    # Step 390 (day_bar=389 = BARS_PER_DAY-1): should force FLAT
    obs, reward, term, trunc, info = env.step(0)
    assert info["action"] == 1, f"Expected forced FLAT action=1, got {info['action']}"
    env.close()


def test_multi_asset_weights():
    """Action weights sum to ~1.0 after normalization."""
    env = MultiAssetEnv()
    env.reset()
    action = np.array([0.2, 0.3, 0.5, 0.0, 0.1])
    obs, reward, term, trunc, info = env.step(action)
    weights = info["weights"]
    assert np.isclose(np.sum(weights), 1.0, atol=1e-5), f"Weights sum to {np.sum(weights)}, expected 1.0"
    env.close()


def test_lob_market_order():
    """Fill price moves in correct direction."""
    lob = LOBSimulator(mid_price=100.0, spread_bps=1.0, kyle_lambda=0.01)
    mid = lob.get_mid_price()
    fill_buy = lob.market_order(1.0, "buy")
    lob2 = LOBSimulator(mid_price=100.0, spread_bps=1.0, kyle_lambda=0.01)
    fill_sell = lob2.market_order(1.0, "sell")
    assert fill_buy > mid, f"Buy fill {fill_buy} should be > mid {mid}"
    assert fill_sell < mid, f"Sell fill {fill_sell} should be < mid {mid}"


def test_gymnasium_checker():
    """Use gymnasium env checker (warn-only)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(NQFuturesEnv(), warn=True)


def test_spaces_valid():
    """Obs and action spaces are valid gymnasium spaces."""
    for env_cls in [NQFuturesEnv, SPYIntradayEnv]:
        env = env_cls()
        assert isinstance(env.observation_space, gym.spaces.Dict)
        assert isinstance(env.action_space, gym.spaces.Discrete)
        env.close()
    env = MultiAssetEnv()
    assert isinstance(env.observation_space, gym.spaces.Dict)
    assert isinstance(env.action_space, gym.spaces.Box)
    env.close()


def test_all_envs_reset_step():
    """All envs: test reset/step don't raise exceptions."""
    for env_cls, action in [(NQFuturesEnv, 0), (SPYIntradayEnv, 0)]:
        env = env_cls()
        obs, info = env.reset()
        assert obs is not None
        obs2, reward, term, trunc, info2 = env.step(action)
        assert obs2 is not None
        assert isinstance(reward, float)
        assert isinstance(term, bool)
        assert isinstance(trunc, bool)
        env.close()

    env = MultiAssetEnv()
    obs, info = env.reset()
    assert obs is not None
    action = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    obs2, reward, term, trunc, info2 = env.step(action)
    assert obs2 is not None
    assert isinstance(reward, float)
    env.close()
