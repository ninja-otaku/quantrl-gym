# QuantRL-Gym

OpenAI Gym environments for institutional-grade trading research.

## Installation

```bash
pip install -e ".[dev]"
```

## Environments

- `NQFuturesEnv` — NQ E-mini futures, 15-min bars, synthetic data
- `SPYIntradayEnv` — SPY 1-min bars, forced flat at market close
- `MultiAssetEnv` — 5-asset continuous portfolio allocation
- `LOBSimulator` — Limit Order Book simulator with Kyle lambda price impact

## License

Apache-2.0
