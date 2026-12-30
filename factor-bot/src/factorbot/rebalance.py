"""Состав портфеля и заявки на дату сигнала (ТЗ 7).

Модуль считает, что держать после ребалансировки, и какие сделки для этого
нужны. К брокеру он не обращается: ТЗ 2 выводит подключение к брокеру за рамки
работ, и зависимость исследовательского пакета от торгового счёта означала бы,
что расчёт нельзя воспроизвести без доступа к чужим деньгам. Позиции и остаток
приходят на вход — файлом или аргументами командной строки.

Два решения, которые стоит знать до чтения кода.

*   **Количества округляются вниз.** Портфель не может стоить дороже, чем есть
    денег, а нехватка пары сотен долларов на исполнении — это не мелочь, а
    отменённая заявка. Остаток уходит в деньги и показывается явно.
*   **Цены — закрытие даты сигнала, нескорректированное.** По такой цене бумага
    действительно торгуется. Исполнение произойдёт на следующем открытии и по
    другой цене, поэтому количества здесь — ориентир, а не точная величина.
    Ровно так же считает и бэктест (`execution_price: next_open`), так что
    расхождение между планом и исполнением — это и есть моделируемое
    проскальзывание, а не ошибка.

Риск-офф обрабатывается как отдельный случай, а не как примечание к таблице.
По ТЗ 7.1 это не «портфель с оговоркой», а другой портфель: весь капитал в
защитном активе. Печатать при этом состав из тридцати акций — приглашение
купить их вопреки правилу.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from factorbot import run as R
from factorbot.config import load_config, load_dotenv
from factorbot.data import pit
from factorbot.data.panel import load_price_panel
from factorbot.portfolio import PortfolioRules, select_portfolio
from factorbot.regime import RegimeRules
from factorbot.universe import UniverseRules, build_universe

log = logging.getLogger(__name__)

#: Сколько истории поднимать в панель. Momentum смотрит на 252 торговых дня,
#: режимный фильтр — на 200; два года закрывают оба с запасом.
PANEL_START_YEARS = 2

#: Издержки ТЗ 8 на оборот, доли. Берутся для оценки, а не для расчёта заявок.
COST_BOUNDS = (0.0010, 0.0025)


@dataclass
class RebalancePlan:
    """Что держать и что для этого сделать."""

    as_of: pd.Timestamp
    risk_off: bool
    benchmark: float
    sma: float
    universe_size: int
    held_value: float
    cash: float
    #: Строка на бумагу: тикер, сектор, цена, балл, есть, цель, сделка.
    table: pd.DataFrame
    unknown: list[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        return self.held_value + self.cash

    @property
    def sells(self) -> pd.DataFrame:
        return self.table[self.table["сделка"] < 0]

    @property
    def buys(self) -> pd.DataFrame:
        return self.table[self.table["сделка"] > 0]

    @property
    def turnover(self) -> float:
        return float(self.table["сделка"].abs().mul(self.table["цена"]).sum())

    @property
    def leftover(self) -> float:
        """Деньги после всех сделок. Отрицательные — план не сходится."""
        return float(self.cash - (self.table["сделка"] * self.table["цена"]).sum())


def _panel_start(as_of: pd.Timestamp | None) -> pd.Timestamp:
    anchor = as_of if as_of is not None else pd.Timestamp.today()
    return anchor - pd.DateOffset(years=PANEL_START_YEARS)


def plan_rebalance(
    cfg,
    conn,
    held: dict[str, float],
    cash: float,
    *,
    as_of: pd.Timestamp | None = None,
    exclude: set[str] | None = None,
) -> RebalancePlan:
    """Считает состав портфеля и сделки на дату сигнала.

    Args:
        held: что уже куплено, тикер → количество бумаг.
        cash: свободные деньги.
        as_of: дата сигнала. По умолчанию последний конец месяца в данных.
        exclude: тикеры, недоступные к покупке у брокера (ТЗ 4.6). Убираются
            из вселенной ДО отбора, а не вычёркиваются из готового портфеля:
            иначе место осталось бы пустым, а лимит по секторам посчитался бы
            по составу, которого не будет. Уже купленные бумаги из этого
            списка продаются как обычно — запрет касается покупки.

    Returns:
        План: состав, сделки, нарушения лимитов.
    """
    panel = load_price_panel(conn, start=_panel_start(as_of).date())
    securities = conn.execute("SELECT * FROM securities").df()
    if as_of is None:
        as_of = panel.month_end_dates()[-1]
    elif as_of not in panel.trading_days:
        raise ValueError(f"{as_of.date()} не торговый день в этой базе")

    tickers = securities.drop_duplicates("permaticker").set_index("permaticker")["ticker"]
    by_symbol = {str(v).upper(): k for k, v in tickers.items()}
    unknown = sorted(t for t in held if t.upper() not in by_symbol)
    if unknown:
        log.warning(
            "Нет в справочнике: %s. Эти бумаги не оценены и в план не вошли — "
            "их стоимость надо учесть вручную.", unknown,
        )
    known = {t: q for t, q in held.items() if t.upper() in by_symbol}
    price = panel.close_unadj.loc[as_of]
    held_value = sum(q * float(price[by_symbol[t.upper()]]) for t, q in known.items())

    rules = RegimeRules.from_config(cfg.regime_filter)
    bench = panel.closeadj[by_symbol[rules.benchmark.upper()]].dropna()
    window = bench.loc[bench.index <= as_of]
    sma = float(window.iloc[-rules.sma_window:].mean())
    level = float(window.iloc[-1])
    risk_off = level < sma

    if risk_off:
        table = _risk_off_table(rules, by_symbol, price, known, held_value + cash)
    else:
        table = _risk_on_table(cfg, conn, panel, securities, as_of, tickers,
                               by_symbol, price, known, held_value + cash,
                               exclude=exclude or set())

    return RebalancePlan(
        as_of=as_of, risk_off=risk_off, benchmark=level, sma=sma,
        universe_size=0 if risk_off else int(table.attrs.get("universe", 0)),
        held_value=held_value, cash=cash, table=table, unknown=unknown,
    )


def _row(ticker, sector, price, score, have, want):
    return {"тикер": ticker, "сектор": sector, "цена": float(price),
            "балл": score, "есть": float(have), "цель": int(want),
            "сделка": int(want) - float(have)}


def _risk_off_table(rules, by_symbol, price, held, total) -> pd.DataFrame:
    """Весь капитал в защитный актив: всё продать, купить SHY."""
    asset = rules.risk_off_asset.upper()
    if asset not in by_symbol:
        raise ValueError(
            f"Защитный актив {asset} отсутствует в базе — риск-офф не исполнить. "
            "Соберите базу с бенчмарком (ТЗ 7.1)."
        )
    rows = [_row(t, "— продать, риск-офф", price[by_symbol[t.upper()]],
                 float("nan"), q, 0) for t, q in sorted(held.items())]
    shy_price = float(price[by_symbol[asset]])
    rows.append(_row(asset, "защитный актив", shy_price, float("nan"),
                     held.get(asset, 0), int(total / shy_price)))
    return pd.DataFrame(rows)


def _risk_on_table(cfg, conn, panel, securities, as_of, tickers, by_symbol,
                   price, held, total, *, exclude=frozenset()) -> pd.DataFrame:
    universe = build_universe(panel, securities, as_of,
                              UniverseRules.from_config(cfg.universe))
    if exclude:
        banned = {str(s).upper() for s in exclude}
        drop = [p for p in universe.index if str(tickers[p]).upper() in banned]
        if drop:
            log.warning("Исключены из отбора как неторгуемые (ТЗ 4.6): %s",
                        sorted(str(tickers[p]) for p in drop))
            universe = universe.drop(index=drop)
    score = R.composite(cfg, conn)(panel, as_of, universe).dropna()
    held_ids = pd.Index([by_symbol[t.upper()] for t in held])
    selected = select_portfolio(score, universe["sector"],
                                PortfolioRules.from_config(cfg.portfolio),
                                held=held_ids)
    target = total / len(selected)

    rows = []
    for permaticker in selected:
        symbol = str(tickers[permaticker])
        p = float(price[permaticker])
        rows.append(_row(symbol, str(universe.loc[permaticker, "sector"]), p,
                         float(score[permaticker]), held.get(symbol, 0),
                         int(target / p)))
    chosen = {r["тикер"].upper() for r in rows}
    for symbol, qty in sorted(held.items()):
        if symbol.upper() in chosen:
            continue
        rows.append(_row(symbol, "— выбыла из портфеля",
                         price[by_symbol[symbol.upper()]], float("nan"), qty, 0))

    table = pd.DataFrame(rows)
    table.attrs["universe"] = len(universe)
    return table


# --------------------------------------------------------------------------- #
# Ввод и вывод
# --------------------------------------------------------------------------- #


def read_held(source: str | Path) -> dict[str, float]:
    """Читает позиции из файла: JSON `{тикер: количество}` или CSV `ticker,qty`.

    Формат определяется по содержимому, а не по расширению: файл, выгруженный
    из брокера под именем `.txt`, всё равно должен читаться.
    """
    text = Path(source).read_text(encoding="utf-8").strip()
    if text.startswith("{"):
        return {str(k).upper(): float(v) for k, v in json.loads(text).items()}
    if text.startswith("["):
        # Список словарей — так отдаёт позиции большинство брокерских API.
        rows = json.loads(text)
        return {str(r["symbol"]).upper(): float(r["qty"]) for r in rows}
    frame = pd.read_csv(Path(source))
    cols = {c.lower(): c for c in frame.columns}
    ticker = cols.get("ticker") or cols.get("symbol")
    qty = cols.get("qty") or cols.get("quantity") or cols.get("количество")
    if not ticker or not qty:
        raise ValueError(
            f"{source}: нужны колонки ticker/symbol и qty/quantity, "
            f"есть {list(frame.columns)}"
        )
    return {str(t).upper(): float(q) for t, q in zip(frame[ticker], frame[qty])}


def parse_inline(items: list[str]) -> dict[str, float]:
    """Позиции из аргументов командной строки: `ТИКЕР=КОЛИЧЕСТВО`."""
    held: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Ожидался вид ТИКЕР=КОЛИЧЕСТВО, получено {item!r}")
        ticker, _, qty = item.partition("=")
        held[ticker.strip().upper()] = float(qty)
    return held


def render(plan: RebalancePlan, cfg) -> str:
    """Человекочитаемый отчёт по плану."""
    out: list[str] = []
    add = out.append
    add(f"ДАТА СИГНАЛА: {plan.as_of.date()}")
    rules = RegimeRules.from_config(cfg.regime_filter)
    add(f"РЕЖИМ: {rules.benchmark} {plan.benchmark:.2f} против "
        f"SMA-{rules.sma_window} {plan.sma:.2f} "
        f"({100 * (plan.benchmark / plan.sma - 1):+.2f}%) → "
        + ("РИСК-ОФФ, весь капитал в " + rules.risk_off_asset
           if plan.risk_off else "риск включён"))
    if plan.unknown:
        add(f"ВНИМАНИЕ: не оценены {plan.unknown} — учтите вручную")
    if not plan.risk_off:
        add(f"Вселенная: {plan.universe_size} бумаг")
    add(f"В бумагах ${plan.held_value:,.2f} + деньги ${plan.cash:,.2f} "
        f"= ${plan.total:,.2f}")

    live = plan.table[plan.table["цель"] > 0]
    if not live.empty:
        add("\n=== СОСТАВ ===")
        add(live[["тикер", "сектор", "цена", "балл", "есть", "цель", "сделка"]]
            .to_string(index=False, float_format=lambda v: f"{v:9.2f}"))

    for title, frame, sign in (("ПРОДАТЬ", plan.sells, -1), ("КУПИТЬ", plan.buys, 1)):
        add(f"\n=== {title} ({len(frame)}) ===")
        if frame.empty:
            add("  нечего")
            continue
        view = frame.assign(**{
            "штук": frame["сделка"].abs(),
            "сумма": (frame["сделка"] * frame["цена"]).abs(),
        })
        add(view[["тикер", "сектор", "цена", "есть", "цель", "штук", "сумма"]]
            .to_string(index=False, float_format=lambda v: f"{v:10.2f}"))
        add(f"  итого ${float(view['сумма'].sum()):,.2f}")

    add(f"\nостаток денег ${plan.leftover:,.2f}"
        + ("   ← НЕ СХОДИТСЯ" if plan.leftover < -1 else ""))
    lo, hi = COST_BOUNDS
    add(f"оборот ${plan.turnover:,.2f} "
        f"({100 * plan.turnover / plan.total:.0f}% портфеля); "
        f"издержки ТЗ 8: ${plan.turnover * lo:,.0f}—${plan.turnover * hi:,.0f}")

    if not plan.risk_off and not live.empty:
        value = live["цель"] * live["цена"]
        weights = 100 * value / plan.total
        add(f"веса {weights.min():.2f}—{weights.max():.2f}% "
            f"(цель {100 / len(live):.2f}%)")
        sectors = value.groupby(live["сектор"]).sum() / plan.total
        add("секторы: " + ", ".join(f"{k} {100 * v:.1f}%"
                                    for k, v in sectors.sort_values(ascending=False).items()))
        cap = float(cfg.portfolio.max_sector_weight)
        add(f"предел ТЗ 7 ({100 * cap:.0f}%): "
            + ("соблюдён" if sectors.max() <= cap + 1e-4
               else f"НАРУШЕН — {sectors.idxmax()}"))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Состав портфеля и заявки на дату сигнала (ТЗ 7)"
    )
    parser.add_argument("positions", nargs="*", metavar="ТИКЕР=КОЛИЧЕСТВО",
                        help="позиции прямо в командной строке")
    parser.add_argument("--held", help="файл с позициями: JSON или CSV")
    parser.add_argument("--cash", type=float, default=0.0, help="свободные деньги")
    parser.add_argument("--db", default="data/processed/signal.duckdb")
    parser.add_argument("--config", default="config/strategy.yaml")
    parser.add_argument("--as-of", type=pd.Timestamp,
                        help="дата сигнала; по умолчанию последний конец месяца")
    parser.add_argument("--exclude", default="",
                        help="тикеры через запятую, недоступные к покупке "
                             "у брокера: убираются из отбора (ТЗ 4.6)")
    parser.add_argument("--out", help="куда записать таблицу плана в CSV")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)-7s %(name)s: %(message)s",
    )
    held = read_held(args.held) if args.held else {}
    held.update(parse_inline(args.positions))
    if not held and args.cash <= 0:
        parser.error("нужны позиции (--held или ТИКЕР=КОЛИЧЕСТВО) либо --cash")

    load_dotenv()
    cfg = load_config(args.config)
    conn = pit.connect(args.db, read_only=True)
    try:
        excluded = {s.strip().upper() for s in args.exclude.split(",") if s.strip()}
        plan = plan_rebalance(cfg, conn, held, args.cash, as_of=args.as_of,
                              exclude=excluded)
        print(render(plan, cfg))
        if args.out:
            plan.table.to_csv(args.out, index=False)
            print(f"\n{args.out}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
