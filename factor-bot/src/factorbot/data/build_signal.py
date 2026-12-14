"""Сборка сигнальной базы: только то, что нужно для портфеля на одну дату.

Это НЕ база для бэктеста. Здесь нет корпоративных действий, а значит нет
доходностей при делистинге (ТЗ 4.1); нет контрольной таблицы DAILY (ТЗ 4.4);
обрезана история. Прогонять на ней бэктест нельзя — числа будут неверными.
Файл называется `signal.duckdb` именно поэтому: его нельзя спутать с
`full.duckdb`, и `periods.py` о нём не знает.

Зачем она есть. Полная база — это 45 млн строк и несколько гигабайт, и
собирается она долго. Для ответа на вопрос «что покупать в эту ребалансировку»
столько истории не нужно: momentum смотрит на 252 торговых дня назад, оборот на
60, порог глубины истории — 14 месяцев. Двух лет хватает с запасом.

Про обрезку истории и фильтр глубины. Дата первой котировки считается по самой
панели. Бумага, торгующаяся с 1995 года, в обрезанной базе выглядит появившейся
в дату начала выгрузки — фильтр «14 месяцев истории» она всё равно проходит.
Бумага, вышедшая на биржу полгода назад, имеет настоящую дату и отсеивается.
То есть обрезка не меняет состав вселенной на сегодняшнюю дату.

Сборка идёт во временный файл и подменяет прежнюю базу только после успеха.
Прежний вариант удалял цель перед загрузкой, и при отказе сети не оставалось
ничего. Так однажды и вышло: база исчезла, а подписка в тот момент была
просрочена, и восстановить её было нечем.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from factorbot.config import load_config, load_dotenv
from factorbot.data import pit, sharadar
from factorbot.data.build import _insert, benchmark_instruments
from factorbot.data.schema import create_all

log = logging.getLogger(__name__)

#: Сколько истории цен брать по умолчанию. 252 торговых дня на momentum плюс
#: запас на праздники, остановки торгов и порог глубины в 14 месяцев.
DEFAULT_PRICE_FLOOR = date(2024, 9, 1)

#: С какой даты брать отчётность по дате подачи. Четыре года покрывают всех, кто
#: ещё отчитывается; кто молчит дольше, в value всё равно не попадёт.
DEFAULT_REPORT_FLOOR = date(2022, 1, 1)

#: Имя файла. Отличие от `full.duckdb` намеренное и проверяется тестом.
SIGNAL_DB_NAME = "signal.duckdb"


class SignalBuildError(RuntimeError):
    """Сборка не дала пригодной базы."""


def build_signal_db(
    cfg,
    provider: sharadar.SharadarProvider,
    *,
    price_floor: date = DEFAULT_PRICE_FLOOR,
    report_floor: date = DEFAULT_REPORT_FLOOR,
    force: bool = False,
) -> Path:
    """Собирает сигнальную базу и возвращает путь к ней.

    Args:
        force: игнорировать суточный кэш сырья. Кэш ключуется датой скачивания,
            а не датой данных: архив, взятый утром до закрытия биржи, содержит
            вчерашние цены, и повторный запуск в тот же день молча возьмёт его
            из кэша. Для ежедневного обновления это ловушка.

    Returns:
        Путь к собранной базе.

    Raises:
        SignalBuildError: если после фильтров не осталось цен или отчётности.
    """
    target = Path(cfg.data.processed_dir) / SIGNAL_DB_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    partial.unlink(missing_ok=True)
    conn = duckdb.connect(str(partial))

    try:
        create_all(conn)

        log.info("справочник")
        tickers_raw = provider.fetch_table("tickers", force=force)
        securities = sharadar.normalize_tickers(tickers_raw)
        log.info("securities: %d строк", _insert(conn, "securities", securities))
        sep_map = sharadar.build_ticker_map(tickers_raw, "stocks")
        sf1_map = sharadar.build_ticker_map(tickers_raw, sharadar.FUNDAMENTALS_TABLE)

        log.info("цены с %s (порциями)", price_floor)
        kept = 0
        for chunk in provider.iter_table("stocks", force=force):
            out = sharadar.normalize_sep(chunk, sep_map)
            out = out.loc[pd.to_datetime(out["date"]).dt.date >= price_floor]
            if not out.empty:
                kept += _insert(conn, "prices", out, quiet=True)
        log.info("prices: %d строк", kept)
        if kept == 0:
            raise SignalBuildError(
                f"После отсечки по {price_floor} не осталось ни одной цены. "
                "Проверьте price_floor и дату последней выгрузки поставщика."
            )

        log.info("отчётность с %s (порциями)", report_floor)
        written = 0
        for chunk in provider.iter_table(sharadar.FUNDAMENTALS_TABLE, force=force):
            out = sharadar.normalize_sf1(chunk, sf1_map, strict=False)
            if out.empty:
                continue
            out = out.loc[pd.to_datetime(out["available_from"]).dt.date >= report_floor]
            if not out.empty:
                written += pit.load_fundamentals(conn, out)
        log.info("fundamentals: %d строк", written)
        if written == 0:
            raise SignalBuildError(
                f"После отсечки по {report_floor} не осталось отчётности. "
                "Без неё value не считается, а композит выродится в momentum."
            )

        log.info("бенчмарк и защитный актив")
        instruments = benchmark_instruments(cfg)
        fund_map = sharadar.build_ticker_map(tickers_raw, sharadar.FUNDS_TABLE)
        fund_sec = sharadar.normalize_tickers(
            tickers_raw, source_table=sharadar.FUNDS_TABLE, only=instruments
        )
        _insert(conn, "securities", fund_sec)
        fund_px = sharadar.normalize_funds(
            provider.fetch_fund_prices(instruments, force=force), fund_map
        )
        fund_px = fund_px.loc[pd.to_datetime(fund_px["date"]).dt.date >= price_floor]
        inserted = _insert(conn, "prices", fund_px)
        if inserted == 0:
            raise SignalBuildError(
                f"Не загружены цены {instruments}: без бенчмарка не работает "
                "режимный фильтр (ТЗ 7.1), а без защитного актива — риск-офф."
            )

        lo, hi, n = conn.execute(
            "SELECT min(date), max(date), count(*) FROM prices"
        ).fetchone()
    except BaseException:
        # Любая ошибка, включая Ctrl+C: недостроенная база не должна подменить
        # рабочую и не должна остаться на диске под видом годной.
        conn.close()
        partial.unlink(missing_ok=True)
        log.error("сборка не удалась — прежняя база не тронута")
        raise

    conn.close()
    partial.replace(target)
    log.info("ГОТОВО: %s — %s, %d цен, файл %s (%.0f МБ)",
             lo, hi, n, target, target.stat().st_size / 1e6)
    log.info("ПОСЛЕДНЯЯ ДОСТУПНАЯ ДАТА ЦЕН: %s", hi)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Сборка сигнальной базы factorbot (не для бэктеста)"
    )
    parser.add_argument("--config", default="config/strategy.yaml")
    parser.add_argument("--force", action="store_true",
                        help="игнорировать суточный кэш сырья")
    parser.add_argument("--price-floor", type=date.fromisoformat,
                        default=DEFAULT_PRICE_FLOOR,
                        help=f"с какой даты брать цены (по умолчанию {DEFAULT_PRICE_FLOOR})")
    parser.add_argument("--report-floor", type=date.fromisoformat,
                        default=DEFAULT_REPORT_FLOOR,
                        help=f"с какой даты брать отчётность "
                             f"(по умолчанию {DEFAULT_REPORT_FLOOR})")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    load_dotenv()
    cfg = load_config(args.config)
    provider = sharadar.SharadarProvider(cache_dir=cfg.data.raw_dir)
    if args.force:
        log.info("--force: сырьё скачивается заново, кэш за сегодня игнорируется")

    try:
        build_signal_db(cfg, provider, price_floor=args.price_floor,
                        report_floor=args.report_floor, force=args.force)
    except sharadar.SubscriptionError as exc:
        # Тариф ключа — не программная ошибка, трейсбек тут только мешает.
        log.error("%s", exc)
        return 2
    except sharadar.RateLimitError as exc:
        log.error("Ключ временно отключён поставщиком за частоту запросов: %s", exc)
        return 3
    except SignalBuildError as exc:
        log.error("%s", exc)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
