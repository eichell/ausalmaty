"""Связывает всё: данные -> тезис -> риск -> заявка -> дневник."""
import uuid
from datetime import datetime, timedelta, timezone

from . import config as c
from .analyst import NoThesis
from .models import Account, Inputs, Thesis
from .risk import daily_limit_hit, review
from .store import Store


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Engine:
    def __init__(self, s: c.Settings, store: Store, broker, data, analyst):
        self.s, self.store, self.broker, self.data, self.analyst = s, store, broker, data, analyst

    # --- сверка с брокером ---
    def reconcile(self) -> Account:
        """Приводит наш учёт в соответствие с брокером. Источник истины — брокер."""
        trades = self.store.state["trades"]
        for sym, t in list(trades.items()):
            if t["status"] != "pending":
                continue
            o = self.broker.order(t["cid"])
            if o is None:
                self.store.incident("Заявка не дошла до брокера", symbol=sym)
                del trades[sym]
            elif o.done and o.filled_qty:
                t.update(status="open", qty=o.filled_qty, entry=o.avg_price)
                self.store.log("filled", symbol=sym, qty=o.filled_qty, price=o.avg_price)
            elif o.done:
                self.store.incident("Покупка не исполнена", symbol=sym, status=o.status)
                del trades[sym]

        held = self.broker.positions()  # строго после заявок, иначе пропустим свежее исполнение
        for sym, t in list(trades.items()):
            if t["status"] == "pending":
                continue
            if sym not in held:
                self._record_exit(sym, t)
                del trades[sym]
            elif not self.broker.has_sell_order(sym) and sym in self.broker.positions():
                self.store.incident("Позиция без стопа", symbol=sym)
                self._protect(sym, t, held[sym])
        self.store.save()

        equity, cash, pnl = self.broker.account()
        a = Account(equity, cash, pnl,
                    positions={x: min(t["qty"], held.get(x, t["qty"])) for x, t in trades.items()},
                    foreign=sorted(set(held) - set(trades)))
        return a

    def _record_exit(self, sym: str, t: dict) -> None:
        price = self.broker.exit_price(
            sym, datetime.fromisoformat(t["opened_at"]) - timedelta(minutes=1))  # запас на расхождение часов
        if price is None:
            self.store.incident("Позиция исчезла, а продажи не найдены", symbol=sym)
            return
        r = (price - t["entry"]) / (t["entry"] - t["stop"]) if t["entry"] > t["stop"] else None
        if r is None:
            self.store.incident("Вход исполнился ниже стопа, R не определён", symbol=sym)
        self.store.log("trade_closed", symbol=sym, qty=t["qty"], entry=t["entry"], exit=price,
                       stop=t["stop"], r=r, opened_at=t["opened_at"], reason=t["reason"])

    def _protect(self, sym: str, t: dict, held: int) -> None:
        """Возвращает стоп. Если цена уже ниже стопа — продаёт."""
        try:
            price, _ = self.data.price(sym)
            qty = min(t["qty"], held)
            if price <= t["stop"]:
                self.broker.close(sym, qty)
                t["status"] = "closing"
            else:
                self.broker.place_stop(sym, qty, t["stop"])
                t["status"] = "open"
        except Exception as e:
            self.store.incident("НЕ УДАЛОСЬ вернуть стоп", symbol=sym, error=repr(e))

    # --- исполнение ---
    def execute(self, t: Thesis, sym: str, qty: int, price: float, a: Account) -> None:
        trades = self.store.state["trades"]
        if t.action == "close":
            trade = trades[sym]
            try:
                self.broker.close(sym, qty)
                trade["status"] = "closing"
                self.store.log("order", side="sell", symbol=sym, qty=qty)
            except Exception as e:
                self.store.incident("Закрытие не удалось", symbol=sym, error=repr(e))
                if not self.broker.has_sell_order(sym):
                    self._protect(sym, trade, qty)
            return
        cid = f"tdr-{sym}-{uuid.uuid4().hex[:16]}"
        trades[sym] = {"cid": cid, "status": "pending", "qty": qty, "entry": None,
                       "stop": round(t.stop, 2), "opened_at": utcnow().isoformat(),
                       "reason": t.reason, "invalidation": t.invalidation}
        self.store.save()  # до отправки: если упадём, сверка найдёт заявку по cid
        a.positions[sym] = qty
        a.cash -= qty * price
        try:
            self.broker.buy(sym, qty, t.stop, cid)
            self.store.log("order", side="buy", symbol=sym, qty=qty, stop=trades[sym]["stop"], cid=cid)
        except Exception as e:  # дошла заявка или нет, решит сверка
            self.store.incident("Ошибка отправки покупки", symbol=sym, error=repr(e))

    def handle(self, t: Thesis, sym: str, inp: Inputs, a: Account, phase: str) -> None:
        known = {i.id for i in inp.items} | {"market"}
        ok, qty, why = review(t, a, inp.price, sym, inp.days_to_earnings, known)
        self.store.log("thesis", phase=phase, symbol=sym, thesis=t.model_dump(), price=inp.price,
                       approved=ok, qty=qty, risk_reason=why)
        print(f"{sym}: {t.action}/{t.confidence} -> {why}" + (f" ({qty} шт.)" if ok else ""), flush=True)
        if not ok or phase == "premarket":
            return
        if self.s.mode == "auto":
            self.execute(t, sym, qty, inp.price, a)
            return
        pending = self.store.state["pending"]
        pending[:] = [p for p in pending if p["symbol"] != sym]
        pid = uuid.uuid4().hex[:6]
        pending.append({"id": pid, "symbol": sym, "thesis": t.model_dump(), "qty": qty, "price": inp.price,
                        "sources": sorted(known), "created": utcnow().isoformat()})
        print(f"  ждёт решения: python -m trader approve {pid}", flush=True)

    # --- анализ ---
    def _analyze(self, sym: str, inp: Inputs, a: Account, today: str) -> Thesis | None:
        calls = self.store.state["calls"]
        if calls.get("date") != today:
            calls.clear()
            calls.update(date=today, n=0)
        if calls["n"] >= self.s.max_calls_per_day:
            print(f"{sym}: исчерпан дневной лимит вызовов модели", flush=True)
            return None
        calls["n"] += 1
        trade = self.store.state["trades"].get(sym)
        position = "нет" if not trade else (
            f"{trade['qty']} шт., вход {trade['entry']}, стоп {trade['stop']}. "
            f"Тезис: {trade['reason']} Опровержение: {trade['invalidation']}")
        try:
            thesis, usage = self.analyst.analyze(sym, inp, position)
        except NoThesis as e:
            self.store.incident("Аналитик не дал тезис", symbol=sym, error=str(e))
            return None
        self.store.log("usage", symbol=sym, **usage)
        self.store.state["seen"][sym] = [i.id for i in inp.items]
        return thesis

    def _new_items(self, sym: str, inp: Inputs) -> bool:
        return bool({i.id for i in inp.items} - set(self.store.state["seen"].get(sym, [])))

    def scan(self, today: str, premarket: bool = False) -> list[tuple[str, Thesis, float]]:
        """Один проход по списку. today — дата торговой сессии в Нью-Йорке."""
        st = self.store.state
        a = self.reconcile()
        a.halted = st["halt_date"] == today
        if not premarket and not a.halted and daily_limit_hit(a):
            a.halted, st["halt_date"] = True, today
            self.store.log("halt", pnl=a.pnl_day)
            print("Дневной лимит убытка: покупки остановлены до завтра.", flush=True)
        if a.foreign:
            print(f"ВНИМАНИЕ: чужие позиции на счёте ({len(a.foreign)}), покупки заблокированы.", flush=True)
        st["pending"] = [p for p in st["pending"] if p["created"][:10] == utcnow().date().isoformat()]

        out = []
        for sym in c.WATCHLIST:
            if self.store.kill_file.exists():
                break
            if a.halted and sym not in a.positions:
                continue
            try:
                inp = self.data.inputs(sym, st["digests"].get(sym))
                if not premarket and utcnow() - inp.price_time > timedelta(minutes=c.MAX_PRICE_AGE_MINUTES):
                    print(f"{sym}: цена устарела, пропускаю", flush=True)
                    continue
                cand = st["candidates"].get(sym)
                if self._new_items(sym, inp):
                    t = self._analyze(sym, inp, a, today)
                elif not premarket and cand and cand["date"] == today:
                    t = Thesis(**cand["thesis"])  # подготовлен до открытия, цена и риск — свежие
                else:
                    continue
                if t is None:
                    continue
                self.handle(t, sym, inp, a, "premarket" if premarket else "session")
                if premarket:
                    st["candidates"][sym] = {"date": today, "thesis": t.model_dump()}
                else:
                    st["candidates"].pop(sym, None)
                out.append((sym, t, inp.price))
            except Exception as e:  # сбой по одной бумаге не должен останавливать остальные
                self.store.incident("Ошибка разбора", symbol=sym, error=repr(e))
            finally:
                self.store.save()
        return out

    # --- ручные команды ---
    def approve(self, pid: str) -> str:
        """Перед отправкой заявка заново проходит движок риска по свежей цене."""
        st = self.store.state
        p = next((p for p in st["pending"] if p["id"] == pid), None)
        if not p:
            return "Такой заявки нет (возможно, истекла)."
        if self.store.kill_file.exists():
            return "Активен kill switch."
        clock = self.broker.clock()
        if not clock.is_open:
            return "Рынок закрыт. Заявка не отправлена."
        sym, t = p["symbol"], Thesis(**p["thesis"])
        a = self.reconcile()
        a.halted = st["halt_date"] == clock.timestamp.date().isoformat()
        price, ts = self.data.price(sym)
        if utcnow() - ts > timedelta(minutes=c.MAX_PRICE_AGE_MINUTES):
            return "Цена устарела, попробуйте ещё раз позже."
        ok, qty, why = review(t, a, price, sym, self.data.days_to_earnings(sym), set(p["sources"]))
        qty = min(qty, p["qty"])  # не больше, чем вы видели
        st["pending"].remove(p)
        self.store.log("approval", id=pid, symbol=sym, approved=ok, qty=qty, price=price, risk_reason=why)
        if not ok:
            return f"Движок риска отклонил по свежей цене {price:.2f}: {why}"
        self.execute(t, sym, qty, price, a)
        return f"{t.action} {sym} x{qty}: отправлено, подробности в дневнике."

    def reject(self, pid: str) -> str:
        st = self.store.state
        before = len(st["pending"])
        st["pending"] = [p for p in st["pending"] if p["id"] != pid]
        self.store.log("approval", id=pid, approved=False, risk_reason="Отклонено вручную.")
        return "Отклонено." if len(st["pending"]) < before else "Такой заявки нет."

    def kill(self) -> bool:
        """Закрывает только позиции этой программы. True — если всё прошло без ошибок."""
        st, ok = self.store.state, True
        st["pending"], st["candidates"] = [], {}
        for sym, t in st["trades"].items():
            try:
                self.broker.close(sym, t["qty"])
                if t["status"] == "open":
                    t["status"] = "closing"
                print(f"KILL: {sym} закрывается", flush=True)
            except Exception as e:
                ok = False
                self.store.incident("KILL не закрыл позицию", symbol=sym, error=repr(e))
        self.store.log("kill", ok=ok)
        return ok
