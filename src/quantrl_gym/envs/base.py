from dataclasses import dataclass

import gymnasium as gym
import numpy as np


@dataclass
class MarketConfig:
    lookback: int = 20
    market_impact_bps: float = 1.0
    commission_per_trade: float = 2.50
    initial_cash: float = 100_000.0
    max_position: float = 1.0


class BaseMarketEnv(gym.Env):
    """Base class for all market environments."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, config: MarketConfig | None = None):
        super().__init__()
        self.config = config or MarketConfig()
        self.observation_space = gym.spaces.Dict(
            {
                "ohlcv": gym.spaces.Box(
                    low=0, high=np.inf, shape=(self.config.lookback, 5), dtype=np.float32
                ),
                "position": gym.spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32),
                "unrealized_pnl": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32
                ),
            }
        )
        self.action_space = gym.spaces.Discrete(3)
        self._ohlcv_data: np.ndarray = np.zeros((1, 5), dtype=np.float32)
        self._current_step: int = 0
        self._position: int = 0  # -1=SHORT, 0=FLAT, 1=LONG
        self._entry_price: float = 0.0
        self._cash: float = self.config.initial_cash

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._current_step = self.config.lookback
        self._position = 0
        self._entry_price = 0.0
        self._cash = self.config.initial_cash
        return self._get_obs(), {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action {action}"

        prev_position = self._position
        # Map action: 0=LONG->+1, 1=FLAT->0, 2=SHORT->-1
        position_map = {0: 1, 1: 0, 2: -1}
        new_position = position_map[int(action)]

        current_price = float(self._ohlcv_data[self._current_step, 3])
        prev_price = float(self._ohlcv_data[self._current_step - 1, 3])
        price_change = current_price - prev_price

        reward = self._compute_reward(prev_position, new_position, price_change)

        self._position = new_position
        if new_position != 0:
            self._entry_price = current_price
        else:
            self._entry_price = 0.0

        self._current_step += 1
        terminated = self._current_step >= len(self._ohlcv_data) - 1
        truncated = False

        obs = self._get_obs()
        info = {"position": self._position, "price": current_price, "reward": reward}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        idx = self._current_step
        lookback = self.config.lookback
        ohlcv = self._ohlcv_data[idx - lookback : idx].astype(np.float32)
        current_price = float(self._ohlcv_data[min(idx, len(self._ohlcv_data) - 1), 3])
        unrealized_pnl = self._position * (current_price - self._entry_price) if self._entry_price != 0.0 else 0.0
        return {
            "ohlcv": ohlcv,
            "position": np.array([float(self._position)], dtype=np.float32),
            "unrealized_pnl": np.array([float(unrealized_pnl)], dtype=np.float32),
        }

    def _compute_reward(self, prev_position: int, new_position: int, price_change: float) -> float:
        pnl = prev_position * price_change
        trade_size = abs(new_position - prev_position)
        slippage = self._apply_slippage(trade_size)
        commission = self.config.commission_per_trade if trade_size > 0 else 0.0
        return float(pnl - slippage - commission)

    def _apply_slippage(self, trade_size: float) -> float:
        """Returns slippage cost = market_impact_bps * abs(trade_size) / 10000"""
        return self.config.market_impact_bps * abs(trade_size) / 10000

    def render(self):
        idx = self._current_step
        price = float(self._ohlcv_data[idx, 3]) if idx < len(self._ohlcv_data) else 0.0
        print(f"Step={idx}, Position={self._position}, Price={price:.2f}")

    def close(self):
        pass
