import argparse

import anthropic
from filelock import Timeout

from . import config, stats
from .analyst import Analyst
from .broker import Broker
from .data import Data
from .engine import Engine
from .runner import Runner
from .store import Store


def check(s, e, client) -> bool:
    """Проверяет доступы. Ничего не покупает и не тратит токены."""
    results = []

    def step(name, fn, required=True):
        try:
            ok, note = fn()
        except Exception as ex:
            ok, note = False, f"{type(ex).__name__}: {str(ex)[:150]}"
        results.append(ok or not required)
        print(f"[{'ок' if ok else '!!' if required else '--'}] {name}: {note}")

    def account():
        equity, cash, _ = e.broker.account()
        return True, f"капитал {equity:,.2f}, деньги {cash:,.2f}"

    def foreign():
        with e.store.session(timeout=30) as st:
            extra = sorted(set(e.broker.positions()) - set(st["trades"]))
        return not extra, f"чужих позиций {len(extra)}" + (": покупки будут заблокированы" if extra else "")

    def earnings():
        got = {x: e.data.days_to_earnings(x) for x in config.WATCHLIST if x not in config.ETFS}
        missing = [x for x, d in got.items() if d is None]
        return not missing, f"неизвестны: {', '.join(missing)} — их покупка заблокирована" if missing else str(got)

    def sec():
        if not s.sec_user_agent:
            return False, "SEC_USER_AGENT не задан, ночью только новости"
        r = e.data._sec("https://data.sec.gov/submissions/CIK0000320193.json")
        return True, r.json()["name"]

    step("Alpaca paper", account)
    step("Отдельный счёт", foreign)
    step("Котировки", lambda: (True, "SPY %.2f (%s)" % e.data.price("SPY")))
    step("Новости", lambda: (True, f"SPY за 72 ч: {len(e.data.news('SPY', 72))}"))
    step("Модель тезисов", lambda: (True, client.models.retrieve(s.analyst_model).id))
    step("Модель сводок", lambda: (True, client.models.retrieve(s.summary_model).id))
    step("Даты отчётов", earnings, required=False)
    step("SEC EDGAR", sec, required=False)
    return all(results)


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m trader")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in [("check", "проверить доступы"), ("run", "работать 24/7"),
                       ("pending", "заявки, ждущие решения"), ("stats", "статистика"),
                       ("kill", "закрыть позиции программы и остановить её")]:
        sub.add_parser(name, help=text)
    for name, text in [("approve", "отправить заявку"), ("reject", "отклонить заявку")]:
        sub.add_parser(name, help=text).add_argument("id")
    sub.add_parser("analyze", help="разобрать одну бумагу без заявок (платный вызов)").add_argument("symbol")
    args = p.parse_args()

    s = config.load()
    store = Store(s.data_dir)
    if args.cmd == "pending":
        with store.session(timeout=300) as st:
            for x in st["pending"]:
                t = x["thesis"]
                print(f"{x['id']}  {t['action']} {x['symbol']} x{x['qty']} @ {x['price']:.2f}, стоп {t['stop']}\n"
                      f"    {t['reason']}\n    Опровержение: {t['invalidation']}")
            if not st["pending"]:
                print("Пусто.")
        return
    if args.cmd == "kill":
        store.kill_file.touch()  # первым делом: работающий цикл увидит файл сам
    if not s.alpaca_key or not s.alpaca_secret:
        raise SystemExit("Нет ключей Alpaca: заполните .env")

    broker, data = Broker(s.alpaca_key, s.alpaca_secret), Data(s)
    # Команды, которым модель не нужна, работают и без ключа Anthropic.
    client = anthropic.Anthropic() if args.cmd in ("check", "run", "analyze") else None
    e = Engine(s, store, broker, data, Analyst(s.analyst_model, s.effort, client) if client else None)

    if args.cmd == "check":
        raise SystemExit(0 if check(s, e, client) else 1)
    if args.cmd == "run":
        Runner(e, client).run()
    elif args.cmd == "stats":
        print(stats.build(store, data))
    elif args.cmd == "analyze":
        sym = args.symbol.upper()
        thesis, usage = e.analyst.analyze(sym, data.inputs(sym, None), "нет")
        store.log("usage", symbol=sym, **usage)
        print(thesis.model_dump_json(indent=2), usage)
    elif args.cmd == "kill":
        try:
            with store.session(timeout=10):
                ok = e.kill()
        except Timeout:  # цикл занят или завис: закрываем, не дожидаясь его
            store.load()
            ok = e.kill()
        raise SystemExit(0 if ok else "Закрылось не всё, см. journal.jsonl")
    else:
        with store.session(timeout=300):
            print(getattr(e, args.cmd)(args.id))


if __name__ == "__main__":
    main()
