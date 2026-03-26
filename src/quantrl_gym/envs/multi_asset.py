import gymnasium as gym
import numpy as np


class MultiAssetEnv(gym.Env):
    """5-asset continuous portfolio allocation.

    action_space: Box(low=0, high=1, shape=(5,)) - weights (softmax normalized)
    observation_space: Dict with "returns": Box(shape=(lookback, 5)), "weights": Box(shape=(5,))
    Reward: daily portfolio return - transaction_cost * turnover
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, n_assets: int = 5, lookback: int = 20, n_bars: int = 1000, seed: int = 42):
        super().__init__()
        self.n_assets = n_assets
        self.lookback = lookback
        self.n_bars = n_bars
        self._init_seed = seed
        self.transaction_cost = 0.001  # 10 bps per unit of turnover

        self.observation_space = gym.spaces.Dict(
            {
                "returns": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(lookback, n_assets), dtype=np.float32
                ),
                "weights": gym.spaces.Box(low=0, high=1, shape=(n_assets,), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Box(low=0, high=1, shape=(n_assets,), dtype=np.float32)

        self._returns_data: np.ndarray = self._generate_correlated_returns(n_bars, n_assets, seed)
        self._current_step: int = lookback
        self._weights: np.ndarray = np.ones(n_assets, dtype=np.float32) / n_assets

    def _generate_correlated_returns(self, n: int, n_assets: int, seed: int) -> np.ndarray:
        """Cholesky decomposition for correlated returns. Correlation matrix: 0.3 avg."""
        rng = np.random.default_rng(seed)
        # Build correlation matrix with ~0.3 avg off-diagonal correlation
        corr = np.full((n_assets, n_assets), 0.3)
        np.fill_diagonal(corr, 1.0)
        # Ensure positive definite
        chol_l = np.linalg.cholesky(corr)
        # Daily returns: mean ~0, vol ~1% per day
        raw = rng.standard_normal((n, n_assets))
        correlated = raw @ chol_l.T
        returns = correlated * 0.01  # scale to ~1% daily vol
        return returns.astype(np.float32)

    def _softmax_weights(self, action: np.ndarray) -> np.ndarray:
        """Convert raw action to softmax-normalized weights."""
        action = np.clip(action, 0, 1)
        total = action.sum()
        if total < 1e-8:
            return np.ones(self.n_assets, dtype=np.float32) / self.n_assets
        return (action / total).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._returns_data = self._generate_correlated_returns(self.n_bars, self.n_assets, seed)
        self._current_step = self.lookback
        self._weights = np.ones(self.n_assets, dtype=np.float32) / self.n_assets
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        new_weights = self._softmax_weights(np.array(action, dtype=np.float32))

        # Compute portfolio return for current bar
        bar_returns = self._returns_data[self._current_step]
        portfolio_return = float(np.dot(self._weights, bar_returns))

        # Transaction cost proportional to turnover
        turnover = float(np.sum(np.abs(new_weights - self._weights)))
        cost = self.transaction_cost * turnover

        reward = portfolio_return - cost

        self._weights = new_weights
        self._current_step += 1
        terminated = self._current_step >= len(self._returns_data)
        truncated = False

        info = {
            "weights": self._weights.copy(),
            "portfolio_return": portfolio_return,
            "turnover": turnover,
            "cost": cost,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self):
        idx = self._current_step
        returns_window = self._returns_data[idx - self.lookback : idx].astype(np.float32)
        return {
            "returns": returns_window,
            "weights": self._weights.copy(),
        }

    def render(self):
        print(f"Step={self._current_step}, Weights={self._weights}")

    def close(self):
        pass
