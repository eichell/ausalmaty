from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field


def _lower(v):
    return v.lower() if isinstance(v, str) else v


class Thesis(BaseModel):
    symbol: str
    action: Annotated[Literal["buy", "close", "hold"], BeforeValidator(_lower)]
    confidence: Annotated[Literal["low", "medium", "high"], BeforeValidator(_lower)]
    reason: str
    stop: float | None = Field(description="Цена стопа. Обязательна для buy, иначе null.")
    invalidation: str = Field(description="Что конкретно должно случиться, чтобы идея оказалась неверной.")
    sources: list[str] = Field(description="Точные id входных данных, например news-123.")


@dataclass
class Item:
    """Один внешний текст: новость или ночная сводка. Всегда недоверенный."""
    id: str
    text: str


@dataclass
class Inputs:
    price: float
    price_time: datetime
    market: str
    items: list[Item]
    days_to_earnings: int | None  # None — неизвестно


@dataclass
class Account:
    equity: float
    cash: float
    pnl_day: float
    positions: dict[str, int] = field(default_factory=dict)  # наши: открытые и ожидающие
    foreign: list[str] = field(default_factory=list)  # позиции, открытые не этой программой
    halted: bool = False  # дневной лимит убытка уже срабатывал сегодня
