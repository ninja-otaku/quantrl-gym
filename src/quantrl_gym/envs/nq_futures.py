import numpy as np

from quantrl_gym.envs.base import BaseMarketEnv, MarketConfig


class NQFuturesEnv(BaseMarketEnv):
    """NQ E-mini futures, 15-min bars, synthetic data.

    Generates synthetic OHLCV via geometric Brownian motion + mean reversion.
    point_value = 20  (NQ contract spec)
    margin_requirement = 0.05  (5% initial margin)
    max_contracts = 5
    """

    point_value = 20
    margin_requirement = 0.05
    max_contracts = 5

    def __init__(self, n_bars: int = 2000, seed: int = 42, config: MarketConfig | None = None):
        super().__init__(config)
        self.n_bars = n_bars
        self._init_seed = seed
        self._ohlcv_data = self._generate_synthetic_ohlcv(n_bars, seed)

    def _generate_synthetic_ohlcv(self, n: int, seed: int) -> np.ndarray:
        """GBM with mean reversion. Returns (n, 5) array: open, high, low, close, volume."""
        rng = np.random.default_rng(seed)
        mu = 0.0001  # drift per bar
        sigma = 0.002  # vol per bar
        theta = 0.01  # mean reversion speed
        s0 = 15000.0  # NQ starting price

        prices = np.zeros(n, dtype=np.float64)
        prices[0] = s0
        log_mean = np.log(s0)

        for i in range(1, n):
            log_p = np.log(prices[i - 1])
            # Ornstein-Uhlenbeck on log price
            drift = mu + theta * (log_mean - log_p)
            shock = sigma * rng.standard_normal()
            prices[i] = prices[i - 1] * np.exp(drift + shock)

        # Build OHLCV from close prices
        ohlcv = np.zeros((n, 5), dtype=np.float32)
        for i in range(n):
            close = prices[i]
            high = close * (1.0 + abs(rng.normal(0, sigma)))
            low = close * (1.0 - abs(rng.normal(0, sigma)))
            open_price = prices[i - 1] if i > 0 else close
            volume = abs(rng.normal(5000, 1000))
            ohlcv[i, 0] = float(open_price)
            ohlcv[i, 1] = float(max(high, open_price, close))
            ohlcv[i, 2] = float(min(low, open_price, close))
            ohlcv[i, 3] = float(close)
            ohlcv[i, 4] = float(max(volume, 100.0))

        return ohlcv

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._ohlcv_data = self._generate_synthetic_ohlcv(self.n_bars, seed)
        return super().reset(seed=seed, options=options)
