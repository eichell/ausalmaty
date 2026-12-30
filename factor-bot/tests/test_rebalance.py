"""Тесты расчёта ребалансировки (ТЗ 7).

База синтетическая, но имена секторов настоящие. Это не косметика: защита,
добавленная вместе с починкой исключения финансов, требует, чтобы сектор из
конфига встречался в справочнике. Фикстура с выдуманными «Sector0» уронила бы
прогон — и правильно сделала бы.
"""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from factorbot.config import load_config
from factorbot.data.schema import create_all
from factorbot.rebalance import (
    parse_inline,
    plan_rebalance,
    read_held,
)

#: Настоящие названия секторов Sharadar. Финансовый обязателен: без него
#: `assert_sector_known` остановит прогон, как и задумано.
SECTORS = ("Financial Services", "Technology", "Industrials",
           "Consumer Cyclical", "Energy", "Healthcare")

DAYS = pd.bdate_range("2024-01-01", periods=560, name="date")
#: Дата сигнала — последний конец месяца панели.
AS_OF = pd.Series(DAYS, index=DAYS).groupby(DAYS.to_period("M")).last().iloc[-1]

#: Шире буфера ТЗ 7 (45). При 40 бумагах удерживаемая не может выпасть
#: из буфера вовсе, и правило «продать выбывшую» нечем проверить.
N_STOCKS = 80
SPY_ID, SHY_ID = 9001, 9002


def _price_rows(permaticker, ticker, series):
    opens = series.shift(1).fillna(series)
    return [{
        "permaticker": int(permaticker), "ticker": ticker, "date": day.date(),
        "open": float(opens.loc[day]), "high": float(series.loc[day]),
        "low": float(series.loc[day]), "close": float(series.loc[day]),
        "closeadj": float(series.loc[day]), "close_unadj": float(series.loc[day]),
        "volume": 1e6, "dollar_volume": 200e6,
    } for day in DAYS]


def _security(permaticker, ticker, sector, category="Domestic Common Stock"):
    return {
        "permaticker": int(permaticker), "ticker": ticker, "name": ticker,
        "exchange": "NYSE", "sector": sector, "industry": "X", "siccode": "1234",
        "category": category, "is_delisted": False,
        "first_price_date": DAYS[0].date(), "last_price_date": DAYS[-1].date(),
    }


def _make_db(path, *, spy_falls: bool):
    """База с акциями, бенчмарком и защитным активом.

    `spy_falls` опускает бенчмарк ниже его средней на последних днях — так
    проверяется ветка риск-офф, не подменяя при этом правила.
    """
    rng = np.random.default_rng(7)
    conn = duckdb.connect(str(path))
    create_all(conn)

    rows, securities = [], []
    for i in range(N_STOCKS):
        permaticker = 1000 + i
        # Разный наклон: нужен разброс по импульсу, иначе отбор произволен.
        drift = 0.0012 * (i - N_STOCKS / 2) / N_STOCKS
        noise = rng.normal(0.0, 0.003, len(DAYS))
        series = pd.Series(40.0 * np.exp(np.cumsum(drift + noise)), index=DAYS)
        rows += _price_rows(permaticker, f"T{permaticker}", series)
        securities.append(_security(permaticker, f"T{permaticker}",
                                    SECTORS[i % len(SECTORS)]))

    base = pd.Series(np.linspace(300.0, 420.0, len(DAYS)), index=DAYS)
    if spy_falls:
        base.iloc[-15:] = np.linspace(400.0, 280.0, 15)
    rows += _price_rows(SPY_ID, "SPY", base)
    rows += _price_rows(SHY_ID, "SHY", pd.Series(80.0, index=DAYS))
    securities.append(_security(SPY_ID, "SPY", "Financial Services", "ETF"))
    securities.append(_security(SHY_ID, "SHY", "Financial Services", "ETF"))

    conn.register("_p", pd.DataFrame(rows))
    conn.execute("INSERT INTO prices SELECT * FROM _p")
    conn.unregister("_p")
    conn.register("_s", pd.DataFrame(securities))
    conn.execute("INSERT INTO securities SELECT * FROM _s")
    conn.unregister("_s")
    conn.close()
    return path


@pytest.fixture
def cfg():
    from pathlib import Path
    return load_config(Path(__file__).resolve().parents[1] / "config" / "strategy.yaml")


@pytest.fixture
def risk_on_db(tmp_path):
    return _make_db(tmp_path / "signal.duckdb", spy_falls=False)


@pytest.fixture
def risk_off_db(tmp_path):
    return _make_db(tmp_path / "signal_off.duckdb", spy_falls=True)


def _plan(db, cfg, held, cash):
    conn = duckdb.connect(str(db), read_only=True)
    try:
        return plan_rebalance(cfg, conn, held, cash, as_of=AS_OF)
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Ввод
# --------------------------------------------------------------------------- #


def test_read_held_accepts_json_object(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"aapl": 10, "MSFT": 5.0}), encoding="utf-8")
    assert read_held(path) == {"AAPL": 10.0, "MSFT": 5.0}


def test_read_held_accepts_broker_style_list(tmp_path):
    """Список словарей — то, что отдаёт брокерское API."""
    path = tmp_path / "h.json"
    path.write_text(json.dumps([{"symbol": "AAPL", "qty": "10"},
                                {"symbol": "MSFT", "qty": "5"}]), encoding="utf-8")
    assert read_held(path) == {"AAPL": 10.0, "MSFT": 5.0}


@pytest.mark.parametrize("header", ["ticker,qty", "symbol,quantity"])
def test_read_held_accepts_csv_in_either_naming(tmp_path, header):
    path = tmp_path / "h.csv"
    path.write_text(f"{header}\nAAPL,10\nMSFT,5\n", encoding="utf-8")
    assert read_held(path) == {"AAPL": 10.0, "MSFT": 5.0}


def test_read_held_rejects_csv_without_recognisable_columns(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text("name,amount\nAAPL,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ticker/symbol"):
        read_held(path)


def test_parse_inline_and_its_error():
    assert parse_inline(["aapl=10", "MSFT=5.5"]) == {"AAPL": 10.0, "MSFT": 5.5}
    with pytest.raises(ValueError, match="ТИКЕР=КОЛИЧЕСТВО"):
        parse_inline(["AAPL 10"])


# --------------------------------------------------------------------------- #
# Расчёт
# --------------------------------------------------------------------------- #


def test_plan_selects_top_n_and_floors_quantities(risk_on_db, cfg):
    plan = _plan(risk_on_db, cfg, {}, 100_000.0)
    assert not plan.risk_off
    live = plan.table[plan.table["цель"] > 0]
    assert len(live) == cfg.portfolio.top_n
    # Округление вниз: цель не может стоить дороже равной доли.
    target = plan.total / len(live)
    assert (live["цель"] * live["цена"] <= target + 1e-9).all()


def test_plan_never_spends_more_than_available(risk_on_db, cfg):
    """Главное свойство: портфель не может стоить дороже, чем есть денег."""
    plan = _plan(risk_on_db, cfg, {}, 100_000.0)
    assert plan.leftover >= 0
    assert plan.leftover < plan.total  # и не оставляет всё в деньгах


def test_held_name_below_the_buffer_is_sold_in_full(risk_on_db, cfg):
    """Бумага, провалившаяся ниже buffer_rank, продаётся целиком (ТЗ 7).

    T1000 задан с самым отрицательным наклоном, то есть он худший по импульсу
    среди восьмидесяти и заведомо вне топ-45.
    """
    worst = "T1000"
    plan = _plan(risk_on_db, cfg, {worst: 100.0}, 100_000.0)
    row = plan.table.loc[plan.table["тикер"] == worst].iloc[0]
    assert row["цель"] == 0
    assert row["сделка"] == -100.0
    assert "выбыла" in row["сектор"]


def test_held_name_inside_the_buffer_is_kept_even_outside_top_n(risk_on_db, cfg):
    """Смысл буфера: не переставлять бумаги на границе отсечки каждый месяц.

    Бумага между top_n и buffer_rank удерживается, хотя сама по себе в тридцатку
    уже не проходит. Без этого портфель платил бы издержки за перестановку шума.
    """
    empty = _plan(risk_on_db, cfg, {}, 100_000.0)
    chosen = list(empty.table.loc[empty.table["цель"] > 0, "тикер"])
    assert len(chosen) == cfg.portfolio.top_n

    # Кандидат: не в тридцатке, но достаточно высоко, чтобы быть в топ-45.
    # Наклон растёт с номером, поэтому берём лучшего из невыбранных.
    outside = max((t for t in (f"T{1000 + i}" for i in range(N_STOCKS))
                   if t not in chosen),
                  key=lambda t: int(t[1:]))
    held = _plan(risk_on_db, cfg, {outside: 100.0}, 100_000.0)
    row = held.table.loc[held.table["тикер"] == outside].iloc[0]
    assert row["цель"] > 0, "удерживаемая бумага из буфера не должна выбывать"


def test_risk_off_moves_everything_into_the_defensive_asset(risk_off_db, cfg):
    """ТЗ 7.1: это не портфель с оговоркой, а другой портфель."""
    held = {"T1000": 50.0, "T1001": 30.0}
    plan = _plan(risk_off_db, cfg, held, 10_000.0)
    assert plan.risk_off
    live = plan.table[plan.table["цель"] > 0]
    assert list(live["тикер"]) == [cfg.regime_filter.risk_off_asset]
    # Все акции проданы целиком.
    stocks = plan.table[plan.table["тикер"].isin(held)]
    assert (stocks["цель"] == 0).all()
    assert plan.leftover >= 0


def test_unknown_tickers_are_reported_not_silently_dropped(risk_on_db, cfg):
    """Бумага вне справочника не должна тихо исчезнуть из расчёта стоимости."""
    plan = _plan(risk_on_db, cfg, {"NOSUCH": 10.0}, 50_000.0)
    assert plan.unknown == ["NOSUCH"]
    assert "NOSUCH" not in set(plan.table["тикер"])


def test_turnover_counts_both_sides(risk_on_db, cfg):
    plan = _plan(risk_on_db, cfg, {}, 100_000.0)
    bought = float((plan.buys["сделка"] * plan.buys["цена"]).sum())
    assert plan.turnover == pytest.approx(bought)
    assert plan.leftover == pytest.approx(plan.cash - bought)


def test_untradable_names_are_removed_before_selection(risk_on_db, cfg):
    """ТЗ 4.6: неторгуемая бумага выбывает из вселенной, а не из готового списка.

    Разница существенная. Вычеркнуть её из готового портфеля значило бы оставить
    место пустым и посчитать лимит по секторам по составу, которого не будет.
    Так брокер отменил заявку по HZO 1 декабря, и портфель уехал в маржу.
    """
    plain = _plan(risk_on_db, cfg, {}, 100_000.0)
    chosen = list(plain.table.loc[plain.table["цель"] > 0, "тикер"])
    banned = chosen[0]

    conn = duckdb.connect(str(risk_on_db), read_only=True)
    try:
        after = plan_rebalance(cfg, conn, {}, 100_000.0, as_of=AS_OF,
                               exclude={banned})
    finally:
        conn.close()

    live = after.table[after.table["цель"] > 0]
    assert banned not in set(live["тикер"]), "запрещённая бумага попала в портфель"
    assert len(live) == cfg.portfolio.top_n, "место должна занять следующая по баллу"


def test_excluded_name_already_held_is_still_sold(risk_on_db, cfg):
    """Запрет касается покупки. Уже купленную бумагу надо продать как обычно."""
    plain = _plan(risk_on_db, cfg, {}, 100_000.0)
    banned = list(plain.table.loc[plain.table["цель"] > 0, "тикер"])[0]

    conn = duckdb.connect(str(risk_on_db), read_only=True)
    try:
        after = plan_rebalance(cfg, conn, {banned: 100.0}, 100_000.0,
                               as_of=AS_OF, exclude={banned})
    finally:
        conn.close()

    row = after.table.loc[after.table["тикер"] == banned].iloc[0]
    assert row["цель"] == 0
    assert row["сделка"] == -100.0
