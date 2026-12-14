#!/usr/bin/env python3
"""Выгружает позиции и остаток со счёта Alpaca в файл для `factorbot.rebalance`.

Лежит в `scripts/`, а не в пакете, намеренно. ТЗ 2 выводит подключение к
брокеру за рамки работ, и зависимость исследовательского кода от торгового
счёта означала бы, что расчёт нельзя воспроизвести без доступа к чужим
деньгам. Пакет принимает позиции на вход; откуда они взялись — его не
касается.

Секретный ключ в коде не фигурирует: его подставляет сетевой прокси сессии по
заголовку `APCA-API-SECRET-KEY`. Передаётся только идентификатор ключа, он
секретом не является.

    python3 scripts/fetch_positions.py --key-id PK... --out held.json
    python3 -m factorbot.rebalance --held held.json --cash $(cat held.cash)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

PAPER = "https://paper-api.alpaca.markets/v2"
LIVE = "https://api.alpaca.markets/v2"


def fetch(base: str, path: str, key_id: str) -> object:
    request = urllib.request.Request(base + path,
                                     headers={"APCA-API-KEY-ID": key_id})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--key-id", default=os.environ.get("ALPACA_API_KEY_ID"),
                        help="идентификатор ключа; по умолчанию из ALPACA_API_KEY_ID")
    parser.add_argument("--live", action="store_true",
                        help="боевой счёт вместо бумажного")
    parser.add_argument("--out", default="held.json", help="куда записать позиции")
    args = parser.parse_args(argv)

    if not args.key_id:
        parser.error("нужен --key-id или переменная ALPACA_API_KEY_ID")
    base = LIVE if args.live else PAPER

    try:
        account = fetch(base, "/account", args.key_id)
        positions = fetch(base, "/positions", args.key_id)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:200]
        print(f"Alpaca ответила {exc.code}: {body}", file=sys.stderr)
        if exc.code in (401, 403):
            print("Ключ не принят. Секрет подставляет прокси; проверьте, что он "
                  "сохранён для этого хоста и парный к переданному --key-id.",
                  file=sys.stderr)
        return 2

    held = {p["symbol"].upper(): float(p["qty"]) for p in positions}
    out = Path(args.out)
    out.write_text(json.dumps(held, ensure_ascii=False, indent=2), encoding="utf-8")
    cash = float(account["cash"])
    # Остаток пишется рядом отдельным файлом: подставлять его в команду удобнее,
    # чем выковыривать из JSON, а смешивать с позициями в одном файле — значит
    # усложнять формат ради одного числа.
    out.with_suffix(".cash").write_text(f"{cash:.2f}\n", encoding="utf-8")

    print(f"счёт {account['account_number']}: {len(held)} позиций, "
          f"деньги ${cash:,.2f}, капитал ${float(account['equity']):,.2f}")
    print(f"{out}  и  {out.with_suffix('.cash')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
