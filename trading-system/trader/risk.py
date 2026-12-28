"""Движок риска. Чистый код: ни модели, ни сети."""
from . import config as c
from .models import Account, Thesis


def daily_limit_hit(a: Account) -> bool:
    # Процент считаем от капитала на начало дня.
    return a.halted or a.pnl_day <= -c.DAILY_LOSS * (a.equity - a.pnl_day)


def review(t: Thesis, a: Account, price: float, symbol: str,
           days_to_earnings: int | None, known_sources: set[str]) -> tuple[bool, int, str]:
    """Возвращает (одобрено, количество, причина). symbol — бумага, которую МЫ просили разобрать."""
    if t.symbol.strip().upper() != symbol:
        return False, 0, f"Тезис про {t.symbol!r}, а спрашивали про {symbol}."
    if symbol not in c.ALLOWED:
        return False, 0, f"{symbol} нет в списке разрешённых."
    if t.action == "hold":
        return False, 0, "Аналитик не видит сделки."
    if t.action == "close":
        # Закрытие уменьшает риск, поэтому разрешено и после дневного лимита.
        if symbol in a.positions:
            return True, a.positions[symbol], "Закрытие одобрено."
        return False, 0, "Нечего закрывать."

    # Дальше только покупки
    if a.foreign:
        return False, 0, "На счёте есть чужие позиции: нужен отдельный paper-счёт."
    if daily_limit_hit(a):
        return False, 0, "Дневной лимит убытка: сегодня не покупаем."
    if symbol in a.positions:
        return False, 0, "Позиция уже открыта."
    if len(a.positions) >= c.MAX_OPEN:
        return False, 0, "Достигнут максимум открытых позиций."
    group = c.ALLOWED[symbol]
    if sum(c.ALLOWED.get(s) == group for s in a.positions) >= c.MAX_PER_GROUP:
        return False, 0, f"Слишком много позиций в группе {group}."
    if symbol not in c.ETFS:
        if days_to_earnings is None:
            return False, 0, "Дата отчёта неизвестна."
        if days_to_earnings <= c.EARNINGS_BLACKOUT_DAYS:
            return False, 0, "Отчёт слишком близко."
    if t.confidence != "high":
        return False, 0, "Берём только высокую уверенность."
    if not t.sources or not set(t.sources) <= known_sources:
        return False, 0, "Тезис ссылается на источники, которых не было на входе."
    if t.stop is None or t.stop >= price:
        return False, 0, "Стоп должен быть ниже цены входа."
    distance = price - t.stop
    if not c.STOP_MIN <= distance / price <= c.STOP_MAX:  # заодно отсекает NaN
        return False, 0, "Стоп слишком близко или слишком далеко."

    qty = int(min(
        c.RISK_PER_TRADE * a.equity / distance,
        c.MAX_POSITION * a.equity / price,
        max(a.cash, 0) / price,  # без плеча
    ))
    if qty < 1:
        return False, 0, "Позиция слишком мала или не хватает денег."
    return True, qty, "Одобрено движком риска."
