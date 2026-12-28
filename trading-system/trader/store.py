"""Состояние (state.json), дневник (journal.jsonl) и отчёты."""
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

EMPTY = {
    "seen": {},  # бумага -> id уже разобранных новостей
    "candidates": {},  # тезисы, подготовленные до открытия
    "trades": {},  # позиции, которыми владеет ЭТА программа
    "pending": [],  # ждут ручного approve
    "digests": {}, "filings_seen": [], "batch": None,
    "done": {}, "calls": {}, "halt_date": None, "last_cycle": None,
}


class Store:
    def __init__(self, root: Path):
        self.root = root
        (root / "reports").mkdir(parents=True, exist_ok=True)
        self.state = json.loads(json.dumps(EMPTY))
        self.kill_file = root / "KILL"

    def lock(self, name: str, timeout: float = -1) -> FileLock:
        return FileLock(str(self.root / f"{name}.lock"), timeout=timeout)

    @contextmanager
    def session(self, timeout: float = -1):
        """Эксклюзивный доступ к состоянию: цикл и CLI-команды не мешают друг другу."""
        with self.lock("state", timeout):
            self.load()
            try:
                yield self.state
            finally:
                self.save()

    def load(self) -> None:
        path = self.root / "state.json"
        fresh = json.loads(json.dumps(EMPTY))
        if path.exists():
            fresh |= json.loads(path.read_text("utf-8"))
        self.state = fresh

    def save(self) -> None:
        tmp = self.root / "state.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.root / "state.json")

    def log(self, event: str, **data) -> None:
        row = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **data}
        with open(self.root / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def incident(self, what: str, **data) -> None:
        print(f"[ИНЦИДЕНТ] {what} {data or ''}", flush=True)
        self.log("incident", what=what, **data)

    def events(self, *kinds: str) -> list[dict]:
        path = self.root / "journal.jsonl"
        if not path.exists():
            return []
        rows = (json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip())
        return [r for r in rows if r["event"] in kinds]

    def report(self, name: str, text: str) -> Path:
        path = self.root / "reports" / f"{name}.md"
        path.write_text(text, "utf-8")
        return path
