from collections import deque
from dataclasses import dataclass


@dataclass
class Order:
    price: float
    size: float
    side: str  # "bid" or "ask"


class LOBSimulator:
    """Limit Order Book simulator with Kyle lambda price impact.

    Kyle lambda: price_impact = lambda * order_flow
    adverse_selection_fraction: fraction of trades that are informed (0.1 default)
    """

    def __init__(
        self,
        mid_price: float = 100.0,
        spread_bps: float = 1.0,
        kyle_lambda: float = 0.01,
        adverse_selection_fraction: float = 0.1,
    ):
        self.mid_price = mid_price
        self.spread_bps = spread_bps
        self.kyle_lambda = kyle_lambda
        self.adverse_selection_fraction = adverse_selection_fraction
        self._bids: deque[Order] = deque()
        self._asks: deque[Order] = deque()
        # Seed the book with initial liquidity
        half_spread = mid_price * spread_bps / 20000.0  # spread_bps / 2 in price terms
        for i in range(5):
            self._bids.append(Order(price=mid_price - half_spread * (i + 1), size=10.0, side="bid"))
            self._asks.append(Order(price=mid_price + half_spread * (i + 1), size=10.0, side="ask"))

    def market_order(self, size: float, side: str) -> float:
        """Execute market order. Returns fill price after impact.

        Buy orders lift the ask (fill price > mid).
        Sell orders hit the bid (fill price < mid).
        Kyle lambda impact moves fill price further in direction of order.
        """
        impact = self.kyle_lambda * size

        if side in ("buy", "bid"):
            half_spread = self.mid_price * self.spread_bps / 20000.0
            fill_price = self.mid_price + half_spread + impact
            # Update mid price (price discovery)
            self.mid_price += impact * self.adverse_selection_fraction
        else:  # sell / ask
            half_spread = self.mid_price * self.spread_bps / 20000.0
            fill_price = self.mid_price - half_spread - impact
            # Update mid price
            self.mid_price -= impact * self.adverse_selection_fraction

        return float(fill_price)

    def limit_order(self, price: float, size: float, side: str):
        """Place a limit order into the book."""
        order = Order(price=price, size=size, side=side)
        if side in ("buy", "bid"):
            self._bids.append(order)
            self._bids = deque(sorted(self._bids, key=lambda o: -o.price))
        else:
            self._asks.append(order)
            self._asks = deque(sorted(self._asks, key=lambda o: o.price))

    def get_best_bid(self) -> float:
        if self._bids:
            return float(self._bids[0].price)
        return float(self.mid_price * (1 - self.spread_bps / 20000.0))

    def get_best_ask(self) -> float:
        if self._asks:
            return float(self._asks[0].price)
        return float(self.mid_price * (1 + self.spread_bps / 20000.0))

    def get_mid_price(self) -> float:
        return float(self.mid_price)

    def get_spread(self) -> float:
        return float(self.get_best_ask() - self.get_best_bid())
