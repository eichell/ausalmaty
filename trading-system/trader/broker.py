"""Alpaca, только paper. Переключателя на реальный счёт нет специально."""
import time
from dataclasses import dataclass
from datetime import datetime

from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (GetOrdersRequest, MarketOrderRequest, StopLossRequest,
                                     StopOrderRequest)

DEAD = {"filled", "canceled", "expired", "rejected", "replaced"}


@dataclass
class OrderInfo:
    status: str
    filled_qty: int
    avg_price: float | None

    @property
    def done(self) -> bool:
        return self.status in DEAD


class Broker:
    def __init__(self, key: str, secret: str):
        self.api = TradingClient(key, secret, paper=True)

    def clock(self):
        return self.api.get_clock()  # .timestamp .is_open .next_open .next_close

    def account(self) -> tuple[float, float, float]:
        a = self.api.get_account()
        return float(a.equity), float(a.cash), float(a.equity) - float(a.last_equity)

    def positions(self) -> dict[str, int]:
        return {p.symbol: int(float(p.qty)) for p in self.api.get_all_positions()}

    def _open_orders(self, symbol: str):
        return self.api.get_orders(GetOrdersRequest(
            status=QueryOrderStatus.OPEN, symbols=[symbol], nested=False, limit=500))

    def has_sell_order(self, symbol: str) -> bool:
        return any(o.side == OrderSide.SELL for o in self._open_orders(symbol))

    def order(self, client_id: str) -> OrderInfo | None:
        try:
            o = self.api.get_order_by_client_id(client_id)
        except APIError as e:
            if e.status_code == 404:
                return None
            raise
        return OrderInfo(o.status.value, int(float(o.filled_qty or 0)),
                         float(o.filled_avg_price) if o.filled_avg_price else None)

    def buy(self, symbol: str, qty: int, stop: float, client_id: str) -> None:
        # OTO: стоп живёт у брокера, даже если программа упадёт. GTC: не сгорает на закрытии.
        self.api.submit_order(MarketOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OTO, stop_loss=StopLossRequest(stop_price=round(stop, 2)),
            client_order_id=client_id))

    def place_stop(self, symbol: str, qty: int, stop: float) -> None:
        self.api.submit_order(StopOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.GTC,
            stop_price=round(stop, 2)))

    def close(self, symbol: str, qty: int) -> None:
        """Снимает заявки ТОЛЬКО по этой бумаге, ждёт отмены и продаёт не больше qty."""
        for o in self._open_orders(symbol):
            try:
                self.api.cancel_order_by_id(o.id)
            except APIError as e:
                if e.status_code not in (404, 422):  # уже исполнена или отменена
                    raise
        for _ in range(20):
            if not self._open_orders(symbol):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"{symbol}: заявки не отменились за 10 секунд")
        held = self.positions().get(symbol, 0)
        if held > 0:
            self.api.submit_order(MarketOrderRequest(
                symbol=symbol, qty=min(qty, held), side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY))

    def exit_price(self, symbol: str, after: datetime) -> float | None:
        """Средняя цена продаж после входа."""
        orders = self.api.get_orders(GetOrdersRequest(
            status=QueryOrderStatus.CLOSED, symbols=[symbol], after=after,
            nested=False, limit=500))
        fills = [(float(o.filled_qty), float(o.filled_avg_price)) for o in orders
                 if o.side == OrderSide.SELL and o.filled_avg_price and float(o.filled_qty or 0) > 0]
        total = sum(q for q, _ in fills)
        return sum(q * p for q, p in fills) / total if total else None
