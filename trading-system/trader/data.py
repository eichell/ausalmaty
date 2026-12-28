"""Входные данные: свечи и новости Alpaca, даты отчётов, документы SEC."""
import html
import json
import re
from datetime import date, datetime, timedelta, timezone

import requests
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest, StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame

from . import config as c
from .models import Inputs, Item

FORMS = {"8-K", "10-Q", "10-K", "8-K/A", "10-Q/A", "10-K/A"}
MAX_DOC_CHARS = 400_000


def strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|ix:header).*?</\1>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()


def describe_bars(bars, price: float) -> str:
    closes = [b.close for b in bars]
    lines = [f"Цена сейчас: {price:.2f}"]
    for n in (1, 5, 20):
        if len(closes) > n:
            lines.append(f"Изменение от закрытия {n} дн. назад: {(price / closes[-n] - 1) * 100:+.1f}%")
    if len(bars) >= 15:
        tr = [max(b.high - b.low, abs(b.high - p.close), abs(b.low - p.close))
              for p, b in zip(bars[-15:-1], bars[-14:])]
        lines.append(f"ATR(14): {sum(tr) / len(tr):.2f}")
    if bars:
        lines.append(f"Мин/макс за {len(bars)} дн.: {min(b.low for b in bars):.2f} / {max(b.high for b in bars):.2f}")
    lines.append("Последние дни (дата O H L C, биржа IEX):")
    lines += [f"{b.timestamp:%Y-%m-%d} {b.open:.2f} {b.high:.2f} {b.low:.2f} {b.close:.2f}" for b in bars[-10:]]
    return "\n".join(lines)


class Data:
    def __init__(self, s: c.Settings):
        self.s = s
        self.stocks = StockHistoricalDataClient(s.alpaca_key, s.alpaca_secret)
        self.newsapi = NewsClient(s.alpaca_key, s.alpaca_secret)
        self._earnings: dict[tuple[str, date], date | None] = {}
        self._ciks: dict[str, int] = {}

    # --- рынок ---
    def bars(self, symbol: str, start: datetime) -> list:
        r = self.stocks.get_stock_bars(StockBarsRequest(
            symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, feed=DataFeed.IEX))
        return r.data.get(symbol, [])

    def price(self, symbol: str) -> tuple[float, datetime]:
        snap = self.stocks.get_stock_snapshot(
            StockSnapshotRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))[symbol]
        return float(snap.latest_trade.price), snap.latest_trade.timestamp

    def news(self, symbol: str, hours: int) -> list[Item]:
        since = datetime.now(timezone.utc) - timedelta(hours=hours)
        found = self.newsapi.get_news(NewsRequest(symbols=symbol, start=since, limit=c.MAX_NEWS))
        return [Item(f"news-{n.id}",
                     f"[{n.created_at:%Y-%m-%d %H:%M} UTC, {n.source}] {n.headline}\n{strip_html(n.summary or '')}")
                for n in found.data.get("news", [])[:c.MAX_NEWS]]

    def inputs(self, symbol: str, digest: dict | None) -> Inputs:
        now = datetime.now(timezone.utc)
        price, ts = self.price(symbol)
        today = now.date()
        past = [b for b in self.bars(symbol, now - timedelta(days=60)) if b.timestamp.date() < today]
        items = self.news(symbol, c.NEWS_LOOKBACK_HOURS)
        if digest:
            items.insert(0, Item(digest["id"], digest["text"]))
        return Inputs(price, ts, describe_bars(past, price), items, self.days_to_earnings(symbol))

    # --- отчёты ---
    def days_to_earnings(self, symbol: str) -> int | None:
        if symbol in c.ETFS:
            return None
        today = datetime.now(timezone.utc).date()
        key = (symbol, today)
        if key not in self._earnings:
            self._earnings[key] = self._next_earnings(symbol, today)
        d = self._earnings[key]
        return (d - today).days if d else None

    def _next_earnings(self, symbol: str, today: date) -> date | None:
        manual = self.s.data_dir / "earnings.json"
        if manual.exists():
            raw = json.loads(manual.read_text("utf-8")).get(symbol)
            if raw and date.fromisoformat(raw) >= today:
                return date.fromisoformat(raw)
        if not self.s.finnhub_key:
            return None
        r = requests.get("https://finnhub.io/api/v1/calendar/earnings", timeout=20,
                         headers={"X-Finnhub-Token": self.s.finnhub_key},
                         params={"symbol": symbol, "from": today, "to": today + timedelta(days=120)})
        r.raise_for_status()
        dates = [date.fromisoformat(e["date"]) for e in r.json().get("earningsCalendar") or [] if e.get("date")]
        return min(dates, default=None)

    # --- SEC EDGAR ---
    def _sec(self, url: str) -> requests.Response:
        r = requests.get(url, headers={"User-Agent": self.s.sec_user_agent}, timeout=30)
        r.raise_for_status()
        return r

    def filings(self, symbol: str, since: date, seen: set[str]) -> list[Item]:
        """Новые 8-K/10-Q/10-K вместе с пресс-релизами (EX-99)."""
        if not self.s.sec_user_agent or symbol in c.ETFS:
            return []
        if not self._ciks:
            table = self._sec("https://www.sec.gov/files/company_tickers.json").json()
            self._ciks = {v["ticker"]: v["cik_str"] for v in table.values()}
        cik = self._ciks[symbol]
        recent = self._sec(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
        out = []
        for form, filed, acc, doc in zip(recent["form"], recent["filingDate"],
                                         recent["accessionNumber"], recent["primaryDocument"]):
            if form not in FORMS or date.fromisoformat(filed) < since or acc in seen:
                continue
            base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
            names = [doc]
            if form.startswith("8-K"):  # сам 8-K — обложка, суть в приложении
                listing = self._sec(f"{base}/index.json").json()["directory"]["item"]
                names += [f["name"] for f in listing
                          if re.search(r"ex[-_]?\d*[-_]?99.*\.html?$", f["name"], re.I)]
            text = "\n\n".join(strip_html(self._sec(f"{base}/{n}").text) for n in names)
            if len(text) > MAX_DOC_CHARS:
                print(f"{symbol} {form} {acc}: обрезано с {len(text)} до {MAX_DOC_CHARS} знаков", flush=True)
                text = text[:MAX_DOC_CHARS] + "\n[ДОКУМЕНТ ОБРЕЗАН]"
            out.append(Item(acc, f"{form} от {filed}\n{text}"))
        return out
