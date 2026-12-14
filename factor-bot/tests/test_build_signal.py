"""Тесты сборки сигнальной базы.

Сеть здесь не используется: проверяются два свойства, которые однажды уже
обошлись дорого, и оба проверяются без поставщика.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from factorbot.config import load_config
from factorbot.data.build_signal import SIGNAL_DB_NAME, build_signal_db

CONFIG = Path(__file__).resolve().parents[1] / "config" / "strategy.yaml"


def test_signal_database_cannot_be_confused_with_the_backtest_one():
    """Разные имена файлов — единственное, что отделяет одну базу от другой.

    В сигнальной базе нет корпоративных действий и обрезана история. Прогон
    бэктеста на ней даст неверные числа и ничем себя не выдаст, поэтому
    совпадение имён недопустимо.
    """
    cfg = load_config(CONFIG)
    assert Path(cfg.data.full_db).name != SIGNAL_DB_NAME


class _ExplodingProvider:
    """Поставщик, падающий на первом же обращении."""

    def fetch_table(self, table, *, force=False):
        raise ConnectionError("сеть недоступна")


def test_failed_build_leaves_the_previous_database_untouched(tmp_path):
    """Сборка не должна уничтожать рабочую базу при отказе.

    Прежний вариант удалял цель перед загрузкой. Однажды закачка упала на
    просроченной подписке, и не осталось ничего: ни новой базы, ни старой.
    """
    cfg = SimpleNamespace(data=SimpleNamespace(processed_dir=str(tmp_path)))
    target = tmp_path / SIGNAL_DB_NAME
    target.write_text("рабочая база", encoding="utf-8")

    with pytest.raises(ConnectionError):
        build_signal_db(cfg, _ExplodingProvider())

    assert target.read_text(encoding="utf-8") == "рабочая база", (
        "прежняя база повреждена"
    )
    leftovers = list(tmp_path.glob("*.part"))
    assert not leftovers, f"недостроенная база осталась на диске: {leftovers}"


def test_failed_build_does_not_create_a_database_where_there_was_none(tmp_path):
    """И не оставляет огрызок там, где базы не было вовсе."""
    cfg = SimpleNamespace(data=SimpleNamespace(processed_dir=str(tmp_path)))

    with pytest.raises(ConnectionError):
        build_signal_db(cfg, _ExplodingProvider())

    assert list(tmp_path.iterdir()) == []
