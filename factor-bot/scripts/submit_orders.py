#!/usr/bin/env python3
"""Отправляет заявки ребалансировки на счёт Alpaca.

ВНЕ ОБЪЁМА ТЗ. Раздел 2 выводит отправку ордеров за рамки работ, а модуль
`factorbot.data.alpaca` фиксирует условие снятия запрета: «до прохождения всех
проверок раздела 9». Проверки прогнаны 30 декабря 2026 года, и стратегия их не
прошла — тест перестановок, Deflated Sharpe и валидация отрицательны.

Скрипт существует по прямому решению владельца счёта, принятому после того, как
эти результаты были ему предъявлены. Счёт бумажный. В пакет `factorbot` код не
входит и входить не должен: там исследовательский код, и его объём задан ТЗ.

    python3 scripts/submit_orders.py orders.csv --key-id PK... --dry-run
    python3 scripts/submit_orders.py orders.csv --key-id PK... --live
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request

PAPER = "https://paper-api.alpaca.markets/v2"
LIVE = "https://api.alpaca.markets/v2"


def call(base, path, key_id, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base + path, data=data,
        headers={"APCA-API-KEY-ID": key_id, "Content-Type": "application/json"},
        method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("plan", help="CSV из factorbot.rebalance")
    p.add_argument("--key-id", required=True)
    p.add_argument("--live", action="store_true", help="действительно отправить")
    p.add_argument("--base", choices=("paper", "live"), default="paper")
    args = p.parse_args(argv)
    base = PAPER if args.base == "paper" else LIVE

    rows = [r for r in csv.DictReader(open(args.plan, encoding="utf-8"))
            if int(float(r["сделка"])) != 0]
    sells = sorted((r for r in rows if int(float(r["сделка"])) < 0),
                   key=lambda r: r["тикер"])
    buys = sorted((r for r in rows if int(float(r["сделка"])) > 0),
                  key=lambda r: r["тикер"])

    # Сверка с фактическим счётом. План посчитан на какой-то момент; если
    # позиции с тех пор изменились, количества в нём уже неверны, и отправлять
    # их нельзя — продадим не столько или купим на чужие деньги.
    actual = {x["symbol"].upper(): float(x["qty"]) for x in call(base, "/positions", args.key_id)}
    drift = []
    for r in rows:
        want_have = float(r["есть"])
        have = actual.get(r["тикер"].upper(), 0.0)
        if abs(have - want_have) > 1e-9:
            drift.append((r["тикер"], want_have, have))
    if drift:
        print("ПОЗИЦИИ РАЗОШЛИСЬ С ПЛАНОМ — отправка отменена:", file=sys.stderr)
        for sym, planned, have in drift:
            print(f"  {sym:<6}в плане {planned:g}, на счёте {have:g}", file=sys.stderr)
        return 2
    print(f"сверка с счётом: совпадает по всем {len(rows)} бумагам")

    print(f"\n{'ОТПРАВКА' if args.live else 'ВХОЛОСТУЮ'}: "
          f"{len(sells)} продаж, {len(buys)} покупок")
    ok, failed = [], []
    for r in sells + buys:
        qty = abs(int(float(r["сделка"])))
        side = "sell" if int(float(r["сделка"])) < 0 else "buy"
        order = {"symbol": r["тикер"], "qty": str(qty), "side": side,
                 "type": "market", "time_in_force": "day"}
        if not args.live:
            print(f"  [вхолостую] {side:<4} {qty:>5} {r['тикер']}")
            continue
        try:
            res = call(base, "/orders", args.key_id, order)
            ok.append((r["тикер"], side, qty, res["id"], res["status"]))
            print(f"  {side:<4} {qty:>5} {r['тикер']:<6} принята ({res['status']})")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:160]
            failed.append((r["тикер"], side, qty, f"HTTP {e.code}: {body}"))
            print(f"  {side:<4} {qty:>5} {r['тикер']:<6} ОТКАЗ — {body}", file=sys.stderr)

    if args.live:
        print(f"\nпринято {len(ok)}, отказов {len(failed)}")
        for sym, side, qty, why in failed:
            print(f"  НЕ ОТПРАВЛЕНО: {side} {qty} {sym} — {why}")
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
