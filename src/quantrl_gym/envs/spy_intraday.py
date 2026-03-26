import numpy as np

from quantrl_gym.envs.base import BaseMarketEnv, MarketConfig

BARS_PER_DAY = 390  # 1-min bars in a trading day (9:30 AM - 4:00 PM)


class SPYIntradayEnv(BaseMarketEnv):
    """SPY 1-min bars, forced flat at market close (step 390).

    Generates 10 days of synthetic intraday bars.
    Intraday pattern: higher vol at open/close (U-shape).
    Force FLAT action at step 390 each day.
    """

    def __init__(self, n_days: int = 10, seed: int = 42, config: MarketConfig | None = None):
        super().__init__(config)
        self.n_days = n_days
        self._init_seed = seed
        self._ohlcv_data = self._generate_synthetic_ohlcv(n_days * BARS_PER_DAY, seed)

    def _generate_synthetic_ohlcv(self, n: int, seed: int) -> np.ndarray:
        """Generate intraday SPY bars with U-shaped volatility pattern."""
        rng = np.random.default_rng(seed)
        mu = 0.00002  # tiny drift per minute
        base_sigma = 0.0005  # base vol per minute
        s0 = 450.0  # SPY starting price

        # U-shape vol multiplier: high at open (bar 0-30) and close (bar 360-390)
        intraday_pos = np.arange(BARS_PER_DAY) / BARS_PER_DAY
        u_shape = 1.0 + 2.0 * (1.0 - 4.0 * (intraday_pos - 0.5) ** 2).clip(0)
        # Actually create a U: peak at start and end
        u_shape = 1.0 + 2.0 * np.exp(-20.0 * intraday_pos) + 2.0 * np.exp(-20.0 * (1.0 - intraday_pos))

        prices = np.zeros(n, dtype=np.float64)
        prices[0] = s0

        for i in range(1, n):
            day_bar = i % BARS_PER_DAY
            sigma = base_sigma * u_shape[day_bar]
            shock = sigma * rng.standard_normal()
            prices[i] = prices[i - 1] * np.exp(mu + shock)

        ohlcv = np.zeros((n, 5), dtype=np.float32)
        for i in range(n):
            close = prices[i]
            sigma_i = base_sigma * u_shape[i % BARS_PER_DAY]
            high = close * (1.0 + abs(rng.normal(0, sigma_i * 0.5)))
            low = close * (1.0 - abs(rng.normal(0, sigma_i * 0.5)))
            open_price = prices[i - 1] if i > 0 else close
            volume = abs(rng.normal(1_000_000, 200_000))
            ohlcv[i, 0] = float(open_price)
            ohlcv[i, 1] = float(max(high, open_price, close))
            ohlcv[i, 2] = float(min(low, open_price, close))
            ohlcv[i, 3] = float(close)
            ohlcv[i, 4] = float(max(volume, 100.0))

        return ohlcv

    def step(self, action: int):
        # Force FLAT at end of each trading day
        day_bar = (self._current_step - self.config.lookback) % BARS_PER_DAY
        if day_bar == BARS_PER_DAY - 1:
            action = 1  # Force FLAT

        obs, reward, terminated, truncated, info = super().step(action)
        info["forced_flat"] = (day_bar == BARS_PER_DAY - 1)
        info["action"] = action
        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._ohlcv_data = self._generate_synthetic_ohlcv(self.n_days * BARS_PER_DAY, seed)
        return super().reset(seed=seed, options=options)
