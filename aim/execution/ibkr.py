"""Interactive Brokers paper execution.

``execution.mode`` defaults to off. Paper mode uses port 7497. Live mode also
requires ``allow_live`` and is refused otherwise. A missing Gateway raises
before any order is built against the socket.
"""

from __future__ import annotations

import time

from aim.execution.recommendations import order_intents


class ExecutionError(RuntimeError):
    """The order was not sent."""


class ExecutionDisabled(ExecutionError):
    """The config keeps the broker connection closed."""


def execution_port(cfg) -> int:
    if str(cfg.execution.mode) == "live":
        return int(cfg.execution.live_port)
    return int(cfg.execution.paper_port)


def assert_mode(cfg) -> str:
    mode = str(cfg.execution.mode)
    if mode == "off":
        raise ExecutionDisabled(
            "Execution is off. Set execution.mode to paper to submit paper orders."
        )
    if mode == "live" and not bool(cfg.execution.allow_live):
        raise ExecutionDisabled("Live trading is locked. execution.allow_live is false.")
    if mode not in {"paper", "live"}:
        raise ExecutionDisabled(f"Unknown execution mode {mode}.")
    return mode


class IBKRBroker:
    """Thin wrapper around ib_insync. Tests use a fake with the same methods."""

    def __init__(self, host: str, port: int, client_id: int):
        self.host = host
        self.port = port
        self.client_id = client_id
        self.ib = None

    def connect(self) -> None:
        try:
            from ib_insync import IB
        except ImportError as exc:
            raise ExecutionError("ib_insync is not installed. Install the broker extra: uv pip install -e '.[broker]'") from exc
        self.ib = IB()
        try:
            self.ib.connect(self.host, self.port, clientId=self.client_id, timeout=5)
        except Exception as exc:
            raise ExecutionError(
                f"IB Gateway is not running. Start it in paper mode and listen on port {self.port}."
            ) from exc

    def buying_power(self) -> float:
        for item in self.ib.accountValues():
            if item.tag == "BuyingPower" and item.currency in {"USD", "BASE"}:
                return float(item.value)
        return 0.0

    def last_price(self, symbol: str) -> float:
        from ib_insync import Stock

        contract = Stock(symbol, "SMART", "USD")
        self.ib.qualifyContracts(contract)
        ticker = self.ib.reqMktData(contract, "", False, False)
        self.ib.sleep(1)
        price = ticker.marketPrice()
        if price != price or price <= 0:
            price = ticker.close
        return float(price or 0)

    def submit_limit(self, symbol: str, action: str, quantity: int, limit_price: float) -> str:
        from ib_insync import LimitOrder, Stock

        contract = Stock(symbol, "SMART", "USD")
        self.ib.qualifyContracts(contract)
        order = LimitOrder(action, quantity, limit_price, tif="DAY")
        trade = self.ib.placeOrder(contract, order)
        return str(trade.order.orderId)

    def status(self, order_id: str) -> dict:
        for trade in self.ib.trades():
            if str(trade.order.orderId) == str(order_id):
                return {
                    "order_id": str(order_id),
                    "status": trade.orderStatus.status,
                    "filled": float(trade.orderStatus.filled or 0),
                    "avg_price": float(trade.orderStatus.avgFillPrice or 0),
                }
        return {"order_id": str(order_id), "status": "Unknown", "filled": 0.0, "avg_price": 0.0}

    def disconnect(self) -> None:
        if self.ib is not None and self.ib.isConnected():
            self.ib.disconnect()


def execute_orders(decision: dict, prices: dict[str, float], cfg, broker=None) -> list[dict]:
    """Submit limit orders. Returns fill records and does not update the state file itself."""
    assert_mode(cfg)
    orders = order_intents(decision, prices, float(cfg.execution.limit_band))
    if not orders:
        return []
    owns_broker = broker is None
    if broker is None:
        broker = IBKRBroker(str(cfg.execution.host), execution_port(cfg), int(cfg.execution.client_id))
        broker.connect()
    try:
        power = float(broker.buying_power())
        buy_notional = sum(
            item["quantity"] * item["limit_price"] for item in orders if item["action"] == "BUY"
        )
        if buy_notional > power:
            raise ExecutionError(
                f"Buy orders need ${buy_notional:,.0f} and buying power is ${power:,.0f}."
            )
        fills = []
        for order in orders:
            order_id = broker.submit_limit(order["symbol"], order["action"], order["quantity"], order["limit_price"])
            fills.append({**order, "order_id": order_id, "status": "Submitted", "filled": 0.0, "avg_price": 0.0})
        attempts = int(cfg.execution.poll_attempts)
        pause = float(cfg.execution.poll_seconds)
        for _ in range(attempts):
            pending = [item for item in fills if item["status"] not in {"Filled", "Cancelled", "Inactive"}]
            if not pending:
                break
            time.sleep(pause)
            for item in fills:
                update = broker.status(item["order_id"])
                item["status"] = update["status"]
                item["filled"] = update["filled"]
                item["avg_price"] = update["avg_price"]
        return fills
    finally:
        if owns_broker:
            broker.disconnect()


def reconcile(state: dict, fills: list[dict], prices: dict[str, float], as_of: str) -> dict:
    """Apply filled shares to the book and recompute weights from the last prices."""
    positions = {item["symbol"]: dict(item) for item in state.get("positions") or []}
    for fill in fills:
        if float(fill.get("filled") or 0) <= 0:
            continue
        symbol = fill["symbol"]
        signed = float(fill["filled"]) if fill["action"] == "BUY" else -float(fill["filled"])
        current = positions.get(symbol, {"symbol": symbol, "shares": 0, "entry_date": as_of, "weight": 0.0})
        if signed > 0 and float(current.get("shares") or 0) <= 0:
            current["entry_date"] = as_of
        current["shares"] = float(current.get("shares") or 0) + signed
        if current["shares"] <= 0:
            positions.pop(symbol, None)
        else:
            positions[symbol] = current
    nav = 0.0
    for position in positions.values():
        price = float(prices.get(position["symbol"]) or 0)
        nav += float(position["shares"]) * price
    if nav <= 0:
        nav = float(state.get("nav") or 0)
    for position in positions.values():
        price = float(prices.get(position["symbol"]) or 0)
        position["weight"] = (float(position["shares"]) * price / nav) if nav else 0.0
    return {"as_of": as_of, "nav": nav, "positions": list(positions.values())}
