"""Прогон бэктеста (ТЗ 13, этап 2).

    python -m factorbot.run --period in_sample --note "базовый momentum"

Доступны momentum и value по отдельности, их композит и режимный фильтр.
Фильтр отключаемый, и `--regime both` прогоняет обе версии рядом: ТЗ 7.1 требует
обязательно сравнить результат с версией без фильтра.

Каждый прогон дописывается в `experiments.log` (ТЗ 9.2.1). Это не отчётность:
число испытаний входит в поправку Deflated Sharpe Ratio, без которой лучший
результат неотличим от результата перебора.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd

from factorbot.backtest.costs import CostModel
from factorbot.backtest.delisting import build_delisting_returns
from factorbot.backtest.engine import run_backtest
from factorbot.config import load_config, load_dotenv
from factorbot.data.panel import load_price_panel
from factorbot.data.periods import PERIODS, open_period, period_path
from factorbot.factors.composite import CompositeRules, combine
from factorbot.factors.momentum import momentum
from factorbot.factors.value import (
    ValueRules,
    assert_sector_known,
    compute_yields,
    value_score,
)
from factorbot.normalize import normalize_within_sector
from factorbot.portfolio import PortfolioRules
from factorbot.regime import RegimeRules, build_regime_filter
from factorbot.report import metrics as M
from factorbot.risk import PositionLimits, StopLossRules, TradeThrottle
from factorbot.universe import UniverseRules

log = logging.getLogger("factorbot.run")

EXPERIMENTS_LOG = Path("experiments.log")


def _momentum_z(cfg):
    """z-оценка импульса. Общая для этапа 2 и композита — расчёт должен быть один."""

    def z(panel, as_of, universe):
        values = momentum(
            panel, as_of,
            lookback_days=int(cfg.factors.momentum.lookback_days),
            skip_days=int(cfg.factors.momentum.skip_days),
        )
        return normalize_within_sector(values.reindex(universe.index), universe["sector"])

    return z


def _value_z(cfg, conn):
    """z-оценка value. Фундаментал читается на каждой дате заново (ТЗ 4.8)."""
    rules = ValueRules.from_config(cfg.factors, cfg.universe)
    # Один раз за прогон, до первого расчёта: имя сектора из конфига обязано
    # существовать в справочнике. Иначе исключение по ТЗ 5 не сработает, и
    # прогон этого не покажет — ровно так и было до декабря 2026.
    assert_sector_known(
        rules.excluded_sector,
        conn.execute("SELECT DISTINCT sector FROM securities").df()["sector"],
    )

    def z(panel, as_of, universe):
        yields = compute_yields(conn, panel, as_of, list(universe.index))
        return value_score(yields, universe["sector"], rules).reindex(universe.index)

    return z


def momentum_only(cfg, conn):
    """Балл этапа 2: чистый импульс, без value и без фильтра (ТЗ 13.2)."""
    return _momentum_z(cfg)


def value_only(cfg, conn):
    """Балл этапа 3: композит доходностей, без momentum и без фильтра (ТЗ 13.3)."""
    return _value_z(cfg, conn)


def composite(cfg, conn):
    """Балл этапа 4: 0.5 * z_momentum + 0.5 * z_value (ТЗ 6.3, 13.4).

    Веса берутся из конфига и не подбираются по результату (ТЗ 9.2.3).
    """
    rules = CompositeRules.from_config(cfg.factors)
    momentum_z, value_z = _momentum_z(cfg), _value_z(cfg, conn)

    def score(panel, as_of, universe):
        return combine({
            "momentum": momentum_z(panel, as_of, universe),
            "value": value_z(panel, as_of, universe),
        }, rules)

    return score


STRATEGIES = {"momentum": momentum_only, "value": value_only, "composite": composite}


@dataclass
class RunContext:
    """Всё, что нужно для прогона, загруженное один раз.

    Соединение остаётся открытым: value читает фундаментал на каждой дате
    ребалансировки (ТЗ 4.8). Закрывать обязан вызывающий.
    """

    cfg: object
    period: object
    panel: object
    securities: pd.DataFrame
    benchmark: pd.Series
    delisting: pd.Series
    conn: object

    def close(self) -> None:
        self.conn.close()


def open_run_context(cfg, period_name: str) -> RunContext:
    """Открывает базу периода и загружает всё общее для любых прогонов."""
    period = PERIODS[period_name]
    conn = open_period(period_name, cfg.data.processed_dir)
    try:
        panel = load_price_panel(conn, end=period.end)
        securities = conn.execute("SELECT * FROM securities").df()
        corp_actions = conn.execute("SELECT * FROM corp_actions").df()
        benchmark = load_benchmark(conn, cfg.reporting.benchmark)
        # Нескорректированная цена, а не closeadj: выплата при поглощении указана
        # в тогдашних долларах, и делить её на цену, пересчитанную от другой
        # базы, нельзя (см. backtest/delisting.py).
        last_prices = (
            panel.close_unadj.ffill().iloc[-1] if len(panel.close_unadj) else pd.Series()
        )
        delisting = build_delisting_returns(securities, corp_actions, last_prices)
    except Exception:
        conn.close()
        raise
    return RunContext(cfg, period, panel, securities, benchmark, delisting, conn)


def execute(context: RunContext, strategy: str, *, regime_enabled: bool | None = None,
            stops_enabled: bool | None = None, score_wrapper=None):
    """Один прогон бэктеста в уже открытом контексте."""
    cfg = context.cfg
    rules = RegimeRules.from_config(cfg.regime_filter)
    if regime_enabled is not None:
        rules = replace(rules, enabled=regime_enabled)

    stop_rules = StopLossRules.from_config(cfg.risk.stop_loss)
    if stops_enabled is not None:
        stop_rules = replace(stop_rules, enabled=stops_enabled)

    score_fn = STRATEGIES[strategy](cfg, context.conn)
    if score_wrapper is not None:
        score_fn = score_wrapper(score_fn)

    return run_backtest(
        context.panel, context.securities,
        score_fn=score_fn,
        universe_rules=UniverseRules.from_config(cfg.universe),
        portfolio_rules=PortfolioRules.from_config(cfg.portfolio),
        cost_model=CostModel.from_config(cfg.costs),
        start=context.period.start,
        end=min(context.period.end, date.today()),
        delisting_returns=context.delisting,
        regime=build_regime_filter(context.panel, context.securities, rules),
        stop_rules=stop_rules,
        limits=PositionLimits.from_config(cfg.risk),
        throttle=TradeThrottle.from_config(cfg.risk),
    )


def load_benchmark(conn, ticker: str) -> pd.Series:
    """Дневная кривая бенчмарка из тех же цен. Пусто, если бумаги нет в базе."""
    df = conn.execute(
        """
        SELECT p.date, p.closeadj
        FROM prices p JOIN securities s USING (permaticker)
        WHERE upper(s.ticker) = upper($ticker) AND p.closeadj IS NOT NULL
        ORDER BY p.date
        """,
        {"ticker": ticker},
    ).df()
    if df.empty:
        log.warning("Бенчмарк %s в базе не найден: сравнение с ним пропущено.", ticker)
        return pd.Series(dtype="float64")
    return df.set_index(pd.to_datetime(df["date"]))["closeadj"].rename(ticker)


def run_tag(args) -> str:
    """Имя прогона в файлах: стратегия, период и включённые оверлеи."""
    parts = [args.strategy, args.period]
    if args.regime in ("on", "both"):
        parts.append("regime")
    if args.stops in ("on", "both"):
        parts.append("stops")
    return "_".join(parts)


def save_curves(args, result, metrics: M.Metrics, benchmark: pd.Series) -> Path:
    """Сохраняет кривую эквити и метрики прогона на диск.

    Пишется всегда, а не по флагу. Причина не в удобстве: без сохранённой кривой
    любой вопрос к прошлому прогону — сверка с опубликованными результатами
    (ТЗ 13.2), пересчёт Deflated Sharpe Ratio, сравнение двух версий — требует
    прогнать бэктест заново. А каждый прогон дописывает строку в журнал испытаний
    (ТЗ 9.2.1) и ужесточает поправку ТЗ 9.2.5. Платить испытанием за цифру,
    которая уже была посчитана, — прямой путь к тому, чтобы поправка перестала
    отражать реальное число проверенных гипотез.
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = run_tag(args)

    curves = pd.DataFrame({
        "equity_net": result.equity_net,
        "equity_gross": result.equity_gross,
    })
    if not benchmark.empty:
        curves["benchmark"] = benchmark.reindex(curves.index)
    path = out / f"equity_{tag}.csv"
    curves.to_csv(path, index_label="date")

    payload = {
        "strategy": args.strategy,
        "period": args.period,
        "regime": args.regime,
        "stops": args.stops,
        "note": args.note,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "metrics_net": metrics.to_dict(),
    }
    (out / f"metrics_{tag}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("Кривая и метрики прогона: %s", path)
    return path


def append_experiment(note: str, strategy: str, period: str, result_line: str) -> None:
    """Дописывает строку в журнал испытаний (ТЗ 9.2.1)."""
    line = (
        f"{datetime.now():%Y-%m-%d %H:%M} | {strategy}/{period} | "
        f"{note or 'без комментария'} | {result_line}\n"
    )
    with EXPERIMENTS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)
    log.info("Записано в %s", EXPERIMENTS_LOG)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Прогон бэктеста factorbot")
    parser.add_argument("--config", default="config/strategy.yaml")
    parser.add_argument("--strategy", default="momentum", choices=sorted(STRATEGIES))
    parser.add_argument("--period", default="in_sample", choices=sorted(PERIODS))
    parser.add_argument("--note", default="", help="что изменено в этом прогоне (ТЗ 9.2.1)")
    parser.add_argument("--capital", type=float, default=None,
                        help="предполагаемый размер капитала для отчёта (ТЗ 8)")
    parser.add_argument(
        "--regime", default="config", choices=["config", "on", "off", "both"],
        help="режимный фильтр ТЗ 7.1; both прогоняет обе версии рядом",
    )
    parser.add_argument(
        "--stops", default="config", choices=["config", "on", "off", "both"],
        help="стоп-лосс (вне ТЗ); both прогоняет обе версии рядом",
    )
    parser.add_argument("--plots", action="store_true", help="сохранить графики")
    parser.add_argument("--save-universe", action="store_true",
                        help="записать состав вселенной по датам в таблицу universe (ТЗ 4.7)")
    parser.add_argument("--decompose", action="store_true",
                        help="разложение вклада: momentum, value и композит рядом (ТЗ 10)")
    parser.add_argument("--out", default="data/processed/report")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    load_dotenv()
    cfg = load_config(args.config)
    if args.capital is None:
        args.capital = cfg.costs.assumed_capital_usd

    base = RegimeRules.from_config(cfg.regime_filter)
    wanted = {
        "config": [base.enabled], "on": [True], "off": [False], "both": [False, True],
    }[args.regime]

    base_stops = StopLossRules.from_config(cfg.risk.stop_loss)
    stop_variants = {
        "config": [base_stops.enabled], "on": [True], "off": [False],
        "both": [False, True],
    }[args.stops]

    context = open_run_context(cfg, args.period)
    try:
        benchmark = context.benchmark
        results = {
            enabled: execute(context, args.strategy, regime_enabled=enabled,
                             stops_enabled=stop_variants[-1])
            for enabled in wanted
        }
        stop_results = {}
        if len(stop_variants) > 1:
            stop_results = {
                enabled: execute(context, args.strategy,
                                 regime_enabled=wanted[-1], stops_enabled=enabled)
                for enabled in stop_variants
            }
    finally:
        context.close()

    primary = results[wanted[-1]]
    result = primary
    net = M.summarize(primary, benchmark)
    gross = M.summarize(primary, benchmark, gross=True)
    _print_report(args, primary, net, gross, benchmark, filtered=wanted[-1])

    if len(results) > 1:
        _print_regime_comparison(results, benchmark)

    if stop_results:
        _print_stop_comparison(stop_results, benchmark)

    if args.decompose:
        _print_decomposition(cfg, args, benchmark,
                             regime_enabled=wanted[-1],
                             stops_enabled=stop_variants[-1])

    if args.save_universe:
        _save_universe(cfg, args.period, primary)

    append_experiment(
        args.note, f"{args.strategy}{'+filter' if wanted[-1] else ''}", args.period,
        f"CAGR {net.cagr:.2%} (до издержек {gross.cagr:.2%}), Sharpe {net.sharpe:.2f}, "
        f"maxDD {net.max_drawdown:.1%}, оборот {net.annual_turnover:.0%}/год",
    )

    save_curves(args, primary, net, benchmark)

    if args.plots:
        from factorbot.report import plots

        out = Path(args.out)
        plots.equity_curve(
            result.equity_net, result.equity_gross, benchmark,
            path=out / f"equity_{args.strategy}_{args.period}.png",
            title=f"{args.strategy} / {args.period}",
        )
        plots.drawdown_curve(
            result.equity_net, path=out / f"drawdown_{args.strategy}_{args.period}.png"
        )
        log.info("Графики: %s", out)

    return 0


def _save_universe(cfg, period_name: str, result) -> None:
    """Пишет состав вселенной в базу периода (ТЗ 4.7).

    Отдельным шагом после прогона: база периода открывается на чтение, и держать
    её открытой на запись весь бэктест незачем.
    """
    from factorbot.universe import save_universe

    path = period_path(cfg.data.processed_dir, period_name)
    conn = duckdb.connect(str(path))
    try:
        save_universe(conn, result.universe_members)
    finally:
        conn.close()


def _print_decomposition(
    cfg, args, benchmark, *, regime_enabled: bool, stops_enabled: bool
) -> None:
    """Разложение вклада: momentum отдельно, value отдельно, композит (ТЗ 10).

    Композит, который не лучше лучшей из своих половин, — повод не радоваться
    результату, а спросить, зачем в нём вторая половина.

    Оверлеи обязаны совпадать с теми, на которых построен отчёт выше. Пока они
    брались из конфига, прогон с `--regime off` печатал композит +0.48% в отчёте
    и −2.88% в разложении — две разные стратегии под одной подписью в одном
    выводе. Такую таблицу нельзя ни сравнить с отчётом, ни проверить.
    """
    context = open_run_context(cfg, args.period)
    try:
        parts = {
            name: M.summarize(
                execute(context, name, regime_enabled=regime_enabled,
                        stops_enabled=stops_enabled),
                benchmark,
            )
            for name in ("momentum", "value", "composite")
        }
    finally:
        context.close()

    overlays = ", ".join(filter(None, [
        "режимный фильтр" if regime_enabled else "без фильтра",
        "стоп-лоссы" if stops_enabled else None,
    ]))
    print(f"\n=== разложение вклада (ТЗ 10); {overlays} ===")
    print(f"{'':24}{'momentum':>14}{'value':>14}{'композит':>14}")
    for label, attr, fmt in [
        ("CAGR", "cagr", "{:.2%}"),
        ("Волатильность", "volatility", "{:.2%}"),
        ("Sharpe", "sharpe", "{:.2f}"),
        ("Макс. просадка", "max_drawdown", "{:.1%}"),
        ("Оборот в год", "annual_turnover", "{:.0%}"),
    ]:
        row = "".join(f"{fmt.format(getattr(parts[n], attr)):>14}"
                      for n in ("momentum", "value", "composite"))
        print(f"{label:<24}{row}")

    best_half = max(parts["momentum"].sharpe, parts["value"].sharpe)
    if parts["composite"].sharpe < best_half:
        print(
            "\n[!] Композит хуже лучшей из своих половин. Это не обязательно "
            "ошибка, но повод спросить, зачем в нём вторая половина."
        )


def _print_stop_comparison(results: dict[bool, object], benchmark) -> None:
    """Стоп-лосса нет в ТЗ, поэтому сравнение с версией без него обязательно.

    Тот же принцип, что ТЗ 7.1 задаёт для режимного фильтра: защита, которую не
    сравнивали с её отсутствием, — лишний параметр, а не защита.
    """
    off, on = M.summarize(results[False], benchmark), M.summarize(results[True], benchmark)
    print("\n=== стоп-лосс: с ним и без него (вне ТЗ) ===")
    print(f"{'':28}{'без стопов':>14}{'со стопами':>14}")
    for label, attr, fmt in [
        ("CAGR", "cagr", "{:.2%}"),
        ("Волатильность", "volatility", "{:.2%}"),
        ("Sharpe", "sharpe", "{:.2f}"),
        ("Макс. просадка", "max_drawdown", "{:.1%}"),
        ("Оборот в год", "annual_turnover", "{:.0%}"),
    ]:
        print(f"{label:<28}{fmt.format(getattr(off, attr)):>14}"
              f"{fmt.format(getattr(on, attr)):>14}")
    print(f"{'Сработало стопов':<28}{'—':>14}{results[True].n_stops:>14}")
    if results[True].throttled:
        print(f"{'Отложено ограничителем':<28}{'—':>14}{results[True].throttled:>14}")


def _print_regime_comparison(results: dict[bool, object], benchmark) -> None:
    """ТЗ 7.1: результаты с фильтром обязательно сравнить с версией без него."""
    off, on = M.summarize(results[False], benchmark), M.summarize(results[True], benchmark)
    print("\n=== режимный фильтр: с ним и без него (ТЗ 7.1) ===")
    print(f"{'':28}{'без фильтра':>14}{'с фильтром':>14}")
    for label, attr, fmt in [
        ("CAGR", "cagr", "{:.2%}"),
        ("Волатильность", "volatility", "{:.2%}"),
        ("Sharpe", "sharpe", "{:.2f}"),
        ("Макс. просадка", "max_drawdown", "{:.1%}"),
        ("Просадка, мес.", "max_drawdown_months", "{:.0f}"),
        ("Отставание от SPY, мес.", "max_underperformance_months", "{:.0f}"),
        ("Оборот в год", "annual_turnover", "{:.0%}"),
    ]:
        print(f"{label:<28}{fmt.format(getattr(off, attr)):>14}"
              f"{fmt.format(getattr(on, attr)):>14}")
    share = results[True].risk_off_share
    print(f"{'Ребалансировок в защите':<28}{'—':>14}{share:>13.0%}")


def _print_delistings(result) -> None:
    """Разбор делистингов портфеля по исходу (ТЗ 4.1).

    Печатается всегда, когда делистинги были. Это самое чувствительное допущение
    проекта: больше половины ушедших бумаг не имеет данных об оплате и считается
    как −100%. Пока цифра не стоит в отчёте, вопрос «сколько результата объясняется
    допущением, а не стратегией» остаётся без ответа, — а однажды ответ был
    «целиком», и заметить это удалось только по невозможному CAGR.
    """
    breakdown = result.delisting_breakdown()
    if breakdown.empty:
        return
    print("   из них по исходу:")
    for outcome, row in breakdown.iterrows():
        print(f"     {outcome:<24}{int(row['событий']):>4} шт., "
              f"вклад {row['вклад, пп']:+.2f} пп")


def _print_report(args, result, net: M.Metrics, gross: M.Metrics, benchmark,
                  *, filtered: bool = False) -> None:
    suffix = " + режимный фильтр" if filtered else ""
    print(f"\n=== {args.strategy}{suffix} / {args.period} ===")
    print(f"Период:                  {result.equity_net.index[0].date()} — "
          f"{result.equity_net.index[-1].date()}  ({net.years:.1f} лет)")
    print(f"Ребалансировок:          {net.n_rebalances}")
    sizes = result.universe_size
    if len(sizes):
        # Медиана считается по датам, где вселенная непуста. Пустые даты — это
        # разогрев (нужно 14 месяцев истории, ТЗ 5), и усреднять их с рабочими
        # значит показывать читателю не размер вселенной, а долю разогрева.
        filled = sizes.loc[sizes > 0]
        empty = len(sizes) - len(filled)
        note = f", пусто на {empty}" if empty else ""
        median = int(filled.median()) if len(filled) else 0
        print(f"Вселенная (медиана):     {median} бумаг  "
              f"(отбор на {len(filled)} датах{note})")
    print(f"Делистингов в портфеле:  {result.delisted_hits}")
    _print_delistings(result)
    print(f"Сделок:                  {result.n_trades}")
    if result.n_stops:
        print(f"Сработало стоп-лоссов:   {result.n_stops}")
    if filtered:
        print(f"Ребалансировок в защите: {len(result.risk_off_dates)} "
              f"({result.risk_off_share:.0%})")
    print()
    print(f"{'':24}{'после издержек':>16}{'до издержек':>16}")
    for label, attr, fmt in [
        ("CAGR", "cagr", "{:.2%}"),
        ("Волатильность", "volatility", "{:.2%}"),
        ("Sharpe", "sharpe", "{:.2f}"),
        ("Sortino", "sortino", "{:.2f}"),
        ("Макс. просадка", "max_drawdown", "{:.1%}"),
        ("Просадка, мес.", "max_drawdown_months", "{:.0f}"),
    ]:
        print(f"{label:<24}{fmt.format(getattr(net, attr)):>16}"
              f"{fmt.format(getattr(gross, attr)):>16}")
    print()
    if not benchmark.empty:
        print(f"Отставание от {benchmark.name}, мес.: {net.max_underperformance_months:.0f}")
    print(f"Оборот:                  {net.annual_turnover:.0%} в год")
    print(f"Средний срок удержания:  {net.average_holding_months:.1f} мес.")
    # ТЗ 8: влияние на цену не моделируется, и допущение живёт только на этом
    # размере капитала. Без цифры в отчёте читатель об этом не узнает.
    capital = float(args.capital)
    print(f"\nДопущение о капитале:    ${capital:,.0f}".replace(",", " "))
    if capital > 10_000_000:
        print("[!] Выше $10 млн допущение об отсутствии влияния на цену "
              "перестаёт работать (ТЗ 8): результат оптимистичен.")

    yearly = M.yearly_returns(result.equity_net, benchmark)
    print("\nПо годам:")
    print(yearly.to_string(float_format=lambda v: f"{v:7.2%}"))

    for flag in M.sanity_warnings(net, yearly):
        print(f"\n[!] {flag}")


if __name__ == "__main__":
    sys.exit(main())
