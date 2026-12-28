"""Расписание 24/7: ночь, предоткрытие, сессия, закрытие."""
import time
from datetime import datetime, timedelta

from filelock import Timeout

from . import config as c
from . import night, stats
from .engine import Engine, utcnow


class Runner:
    def __init__(self, engine: Engine, anthropic_client):
        self.e, self.client = engine, anthropic_client
        self.store = engine.store

    def tick(self) -> bool:
        """Один шаг. False — сработал kill switch и всё закрыто."""
        with self.store.session() as st:
            if self.store.kill_file.exists():
                return not self.e.kill()  # не всё закрылось — повторим через минуту
            clock = self.e.broker.clock()
            if clock.is_open:
                last = st["last_cycle"]
                if not last or utcnow() - datetime.fromisoformat(last) >= timedelta(minutes=c.CYCLE_MINUTES):
                    st["last_cycle"] = utcnow().isoformat()
                    st["done"]["session"] = clock.timestamp.date().isoformat()
                    self.e.scan(st["done"]["session"])
                return True
            self._closed(st, clock)
            return True

    def _closed(self, st: dict, clock) -> None:
        done, today = st["done"], clock.timestamp.date().isoformat()
        if done.get("session") and done.get("review") != done["session"]:
            day = done["session"]
            done["review"] = day
            self.e.reconcile()
            stats.snapshot(self.store, self.e.broker, self.e.data, day)
            print("Итоги дня:", self.store.report(f"{day}-review", stats.build(self.store, self.e.data)), flush=True)

        if st["batch"]:
            night.collect(self.client, self.store)

        opening = clock.next_open.date().isoformat()
        left = clock.next_open - clock.timestamp
        if left <= timedelta(minutes=c.PREMARKET_MINUTES):
            if done.get("premarket") != opening:
                done["premarket"] = opening
                found = self.e.scan(opening, premarket=True)
                text = "\n\n".join(
                    f"## {s}: {t.action} / {t.confidence}\n\nЦена {p:.2f}, стоп {t.stop}\n\n{t.reason}\n\n"
                    f"**Опровержение:** {t.invalidation}\n\n**Источники:** {', '.join(t.sources)}"
                    for s, t, p in found) or "Нового нет."
                print("Перед открытием:", self.store.report(f"{opening}-premarket", text), flush=True)
        # Ночь: один пакет на каждую будущую сессию, не раньше 20:00 по Нью-Йорку
        elif not st["batch"] and done.get("night") != opening and left <= timedelta(hours=13, minutes=30):
            done["night"] = opening
            night.submit(self.client, self.e.s, self.store, self.e.data, today)

    def run(self) -> None:
        try:
            with self.store.lock("run", timeout=0):
                print(f"Запущено. Режим {self.e.s.mode}, счёт paper.", flush=True)
                while True:
                    try:
                        if not self.tick():
                            print("Kill switch: позиции закрыты, выхожу. Удалите файл KILL перед новым запуском.")
                            return
                    except Exception as e:  # сеть или API: записали и пробуем снова
                        self.store.incident("Сбой шага", error=repr(e))
                    for _ in range(12):
                        time.sleep(5)
                        if self.store.kill_file.exists():
                            break
        except Timeout:
            raise SystemExit("Программа уже запущена в этой папке данных.")
