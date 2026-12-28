"""Настройки. Лимиты риска намеренно в коде, а не в .env: менять их надо осознанно."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Лимиты риска: решаются заранее, до первой сделки ---
MAX_POSITION = 0.05  # не больше 5% капитала в одной бумаге
RISK_PER_TRADE = 0.01  # не больше 1% капитала под риском в сделке
DAILY_LOSS = 0.03  # -3% за день: новых покупок сегодня нет
MAX_OPEN = 5
MAX_PER_GROUP = 2
STOP_MIN, STOP_MAX = 0.01, 0.10  # расстояние до стопа
EARNINGS_BLACKOUT_DAYS = 2

ALLOWED = {  # бумага -> группа корреляции
    "AAPL": "big_tech", "MSFT": "big_tech", "QQQ": "big_tech",
    "NVDA": "semis", "AMD": "semis",
    "SPY": "index", "XLE": "energy",
}
ETFS = {"SPY", "QQQ", "XLE"}  # отчётов не бывает
WATCHLIST = list(ALLOWED)

# --- Расписание ---
CYCLE_MINUTES = 15
PREMARKET_MINUTES = 45
NEWS_LOOKBACK_HOURS = 72
MAX_NEWS = 20
MAX_PRICE_AGE_MINUTES = 20

# --- Когда вообще думать о реальных деньгах ---
READY_MIN_DAYS = 60
READY_MIN_TRADES = 30


@dataclass(frozen=True)
class Settings:
    alpaca_key: str
    alpaca_secret: str
    mode: str
    analyst_model: str
    summary_model: str
    effort: str
    max_calls_per_day: int
    finnhub_key: str
    sec_user_agent: str
    data_dir: Path


def load() -> Settings:
    env = os.environ.get
    mode = env("MODE", "manual").strip().lower()
    if mode not in ("manual", "auto"):
        raise SystemExit(f"MODE должен быть manual или auto, а не {mode!r}")
    return Settings(
        alpaca_key=env("ALPACA_API_KEY") or env("ALPACA_API_KEY_ID") or "",
        alpaca_secret=env("ALPACA_SECRET_KEY") or env("ALPACA_API_SECRET_KEY") or "",
        mode=mode,
        analyst_model=env("ANALYST_MODEL", "claude-opus-5-6"),
        summary_model=env("SUMMARY_MODEL", "claude-sonnet-5-6"),
        effort=env("ANALYST_EFFORT", "medium"),
        max_calls_per_day=int(env("MAX_CALLS_PER_DAY", "60")),
        finnhub_key=env("FINNHUB_API_KEY", ""),
        sec_user_agent=env("SEC_USER_AGENT", ""),
        data_dir=Path(env("DATA_DIR", "data")),
    )
