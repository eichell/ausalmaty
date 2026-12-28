"""Вечерний разбор и честная статистика."""
from collections import defaultdict
from datetime import date, datetime

from . import config as c

HORIZON = 10  # торговых дней на проверку отклонённой идеи
# $ за 1 млн токенов: вход, выход, чтение кэша, запись кэша
PRICES = {"claude-opus-5-6": (4, 20, 0.2, 5), "claude-sonnet-5-6": (2, 10, 0.1, 2.5)}


def shadow_r(price: float, stop: float, bars: list) -> float | None:
    """Что было бы с идеей в R: выход по стопу (с учётом гэпа) или по последней цене."""
    if not bars or stop is None or stop >= price:
        return None
    for b in bars[:HORIZON]:
        if b.low <= stop:
            return (min(b.open, stop) - price) / (price - stop)
    return (bars[:HORIZON][-1].close - price) / (price - stop)


def max_drawdown(equity: list[float]) -> float:
    peak, worst = float("-inf"), 0.0
    for e in equity:
        peak = max(peak, e)
        worst = max(worst, 1 - e / peak)
    return worst


def cost(rows: list[dict]) -> tuple[float, int]:
    """Сумма в $ и число вызовов моделей без известной цены."""
    total, unknown = 0.0, 0
    for r in rows:
        p = PRICES.get(r["model"])
        if not p:
            unknown += 1
            continue
        usd = sum(n * x for n, x in zip((r["input"], r["output"], r["cache_read"], r["cache_write"]), p)) / 1e6
        total += usd * (0.5 if r.get("batch") else 1)
    return total, unknown


def snapshot(store, broker, data, day: str) -> None:
    equity, _, pnl = broker.account()
    spy, _ = data.price("SPY")
    store.log("equity", date=day, equity=equity, pnl=pnl, spy=spy)


def build(store, data) -> str:
    out = ["# Статистика", ""]
    rs = [e["r"] for e in store.events("trade_closed") if e["r"] is not None]
    avg = sum(rs) / len(rs) if rs else None
    eq = store.events("equity")
    incidents = store.events("incident")
    days = (date.fromisoformat(eq[-1]["date"]) - date.fromisoformat(eq[0]["date"])).days if eq else 0

    out.append(f"- Закрытых сделок: {len(rs)}")
    if rs:
        out.append(f"- Ожидание: {avg:+.2f}R на сделку, прибыльных {sum(r > 0 for r in rs) / len(rs):.0%}")
    mine = spy = None
    if len(eq) > 1:
        mine, spy = eq[-1]["equity"] / eq[0]["equity"] - 1, eq[-1]["spy"] / eq[0]["spy"] - 1
        out.append(f"- Счёт {mine:+.2%} против SPY {spy:+.2%} за {days} дн. (SPY без дивидендов)")
        out.append(f"- Максимальная просадка: {max_drawdown([e['equity'] for e in eq]):.2%}")
    usd, unknown = cost(store.events("usage"))
    out.append(f"- Расход на модели: ${usd:.2f}" + (f" + {unknown} вызовов без известной цены" if unknown else ""))
    out.append(f"- Инцидентов: {len(incidents)}")

    groups, cache = defaultdict(list), {}
    for e in store.events("thesis"):
        t = e["thesis"]
        if t["action"] != "buy" or e["approved"]:
            continue
        sym, when = e["symbol"], datetime.fromisoformat(e["time"])
        if sym not in c.ALLOWED or t["stop"] is None:
            continue
        if (sym, when.date()) not in cache:
            cache[sym, when.date()] = [b for b in data.bars(sym, when) if b.timestamp.date() > when.date()]
        r = shadow_r(e["price"], t["stop"], cache[sym, when.date()])
        if r is not None:
            groups[e["risk_reason"]].append(r)
    if groups:
        out += ["", f"## Что было бы с отклонёнными покупками (до {HORIZON} торговых дней)", ""]
        out += [f"- {why} — {len(v)} шт., в среднем {sum(v) / len(v):+.2f}R" for why, v in sorted(groups.items())]

    checks = [
        (f"не меньше {c.READY_MIN_DAYS} дней в paper", days >= c.READY_MIN_DAYS),
        (f"не меньше {c.READY_MIN_TRADES} закрытых сделок", len(rs) >= c.READY_MIN_TRADES),
        ("положительное ожидание", avg is not None and avg > 0),
        ("лучше SPY", mine is not None and mine > spy),
        ("ноль инцидентов", bool(eq) and not incidents),
    ]
    out += ["", "## Критерии перед реальными деньгами", ""]
    out += [f"- [{'x' if ok else ' '}] {name}" for name, ok in checks]
    if incidents:
        out += ["", "## Последние инциденты", ""]
        out += [f"- {i['time'][:16]} {i['what']} {i.get('symbol', '')}" for i in incidents[-10:]]
    return "\n".join(out) + "\n"
