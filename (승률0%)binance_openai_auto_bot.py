from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, quote

import numpy as np
import pandas as pd
import requests

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None


# =========================
# .env loader
# =========================
def load_env_file(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


load_env_file()


@dataclass
class Config:
    # Binance
    symbol: str = os.getenv("BINANCE_SYMBOL", "BTCUSDT").upper()
    api_key: str = os.getenv("BINANCE_ACCESS_KEY", os.getenv("BINANCE_API_KEY", ""))
    api_secret: str = os.getenv("BINANCE_SECRET_KEY", os.getenv("BINANCE_API_SECRET", ""))
    testnet: bool = os.getenv("BINANCE_TESTNET", "false").lower() == "true"
    leverage: int = int(os.getenv("BINANCE_LEVERAGE", "10"))
    margin_type: str = os.getenv("MARGIN_TYPE", "ISOLATED").upper()
    position_size_fraction: float = float(os.getenv("POSITION_SIZE_FRACTION", "0.50"))
    binance_timeout_sec: int = int(os.getenv("BINANCE_TIMEOUT_SEC", "20"))

    # Run mode
    dry_run: bool = os.getenv("DRY_RUN", "true").lower() == "true"
    run_mode: str = os.getenv("RUN_MODE", "loop").lower()
    run_on_start: bool = os.getenv("RUN_ON_START", "false").lower() == "true"
    schedule_buffer_sec: int = int(os.getenv("SCHEDULE_BUFFER_SEC", "8"))

    # OpenAI
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5.4")
    openai_timeout_sec: int = int(os.getenv("OPENAI_TIMEOUT_SEC", "45"))

    # Strategy
    min_confidence: float = float(os.getenv("MIN_CONFIDENCE", "0.80"))
    min_rr: float = float(os.getenv("MIN_RR", "1.8"))
    bb_length: int = int(os.getenv("BB_LENGTH", "20"))
    bb_stddev: float = float(os.getenv("BB_STDDEV", "2.5"))
    news_filter_enabled: bool = os.getenv("NEWS_FILTER_ENABLED", "true").lower() == "true"
    news_refresh_minutes: int = int(os.getenv("NEWS_REFRESH_MINUTES", "15"))

    # Telegram main
    telegram_main_enabled: bool = os.getenv("TELEGRAM_MAIN_ENABLED", os.getenv("TELEGRAM_ENABLED", "false")).lower() == "true"
    telegram_main_bot_token: str = os.getenv("TELEGRAM_MAIN_BOT_TOKEN", os.getenv("TELEGRAM_BOT_TOKEN", ""))
    telegram_main_chat_id: str = os.getenv("TELEGRAM_MAIN_CHAT_ID", os.getenv("TELEGRAM_CHAT_ID", ""))
    telegram_main_send_startup: bool = os.getenv("TELEGRAM_MAIN_SEND_STARTUP", os.getenv("TELEGRAM_SEND_STARTUP", "false")).lower() == "true"
    telegram_main_send_cycle: bool = os.getenv("TELEGRAM_MAIN_SEND_CYCLE", os.getenv("TELEGRAM_SEND_CYCLE", "true")).lower() == "true"
    telegram_main_send_errors: bool = os.getenv("TELEGRAM_MAIN_SEND_ERRORS", os.getenv("TELEGRAM_SEND_ERRORS", "true")).lower() == "true"
    telegram_main_disable_web_preview: bool = os.getenv("TELEGRAM_MAIN_DISABLE_WEB_PREVIEW", os.getenv("TELEGRAM_DISABLE_WEB_PREVIEW", "true")).lower() == "true"
    telegram_main_message_language: str = os.getenv("TELEGRAM_MAIN_MESSAGE_LANGUAGE", os.getenv("TELEGRAM_MESSAGE_LANGUAGE", "both")).lower()
    telegram_main_send_notice: bool = os.getenv("TELEGRAM_MAIN_SEND_NOTICE", "true").lower() == "true"

    # Telegram private
    telegram_private_enabled: bool = os.getenv("TELEGRAM_PRIVATE_ENABLED", "false").lower() == "true"
    telegram_private_bot_token: str = os.getenv("TELEGRAM_PRIVATE_BOT_TOKEN", "")
    telegram_private_chat_id: str = os.getenv("TELEGRAM_PRIVATE_CHAT_ID", "")
    telegram_private_send_startup: bool = os.getenv("TELEGRAM_PRIVATE_SEND_STARTUP", "false").lower() == "true"
    telegram_private_send_cycle: bool = os.getenv("TELEGRAM_PRIVATE_SEND_CYCLE", "false").lower() == "true"
    telegram_private_send_errors: bool = os.getenv("TELEGRAM_PRIVATE_SEND_ERRORS", "true").lower() == "true"
    telegram_private_send_weekly_report: bool = os.getenv("TELEGRAM_PRIVATE_SEND_WEEKLY_REPORT", "true").lower() == "true"
    telegram_private_send_stoploss_postmortem: bool = os.getenv("TELEGRAM_PRIVATE_SEND_STOPLOSS_POSTMORTEM", "true").lower() == "true"
    telegram_private_disable_web_preview: bool = os.getenv("TELEGRAM_PRIVATE_DISABLE_WEB_PREVIEW", "true").lower() == "true"
    telegram_private_message_language: str = os.getenv("TELEGRAM_PRIVATE_MESSAGE_LANGUAGE", "kr").lower()

    # Weekly report
    weekly_report_weekday: int = int(os.getenv("WEEKLY_REPORT_WEEKDAY", "0"))
    weekly_report_hour: int = int(os.getenv("WEEKLY_REPORT_HOUR", "9"))
    weekly_report_minute: int = int(os.getenv("WEEKLY_REPORT_MINUTE", "5"))
    weekly_report_lookback_days: int = int(os.getenv("WEEKLY_REPORT_LOOKBACK_DAYS", "7"))
    weekly_report_timezone: str = os.getenv("WEEKLY_REPORT_TIMEZONE", "Asia/Seoul")

    # Score weights
    score_weight_htf: float = 30.0
    score_weight_15m: float = 25.0
    score_weight_1h: float = 25.0
    score_weight_news: float = 10.0
    score_weight_rr: float = 10.0


CONFIG = Config()


# =========================
# Paths / time / logging
# =========================
def base_dir() -> Path:
    return Path(__file__).resolve().parent


def get_db_path() -> Path:
    return Path(os.getenv("DB_PATH", str(base_dir() / "bot_state.db")))


def get_log_path() -> Path:
    return Path(os.getenv("LOG_PATH", str(base_dir() / "trade_bot_log.jsonl")))


def get_news_cache_path() -> Path:
    return base_dir() / "news_signal_cache.json"


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_iso() -> str:
    return now_utc().isoformat()


def get_local_now() -> datetime:
    if ZoneInfo is not None:
        try:
            return now_utc().astimezone(ZoneInfo(CONFIG.weekly_report_timezone))
        except Exception:
            pass
    return now_utc() + timedelta(hours=9)


def log_event(kind: str, payload: Dict[str, Any]) -> None:
    line = {"ts": now_iso(), "kind": kind, "payload": payload}
    text = json.dumps(line, ensure_ascii=False)
    print(text, flush=True)
    lp = get_log_path()
    ensure_parent_dir(lp)
    with open(lp, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except Exception:
        return default


def json_dump_safe(v: Any) -> str:
    try:
        return json.dumps(v, ensure_ascii=False)
    except Exception:
        return "{}"


# =========================
# SQLite
# =========================
def init_db() -> None:
    db = get_db_path()
    ensure_parent_dir(db)
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_time TEXT NOT NULL,
            entry_price REAL NOT NULL,
            stop_loss REAL NOT NULL,
            take_profit REAL NOT NULL,
            rr REAL NOT NULL,
            grade TEXT NOT NULL,
            score_total REAL DEFAULT 0,
            qty REAL DEFAULT 0,
            status TEXT NOT NULL,
            decision_json TEXT,
            snapshot_json TEXT,
            news_json TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS exits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            exit_time TEXT NOT NULL,
            exit_price REAL NOT NULL,
            exit_reason TEXT NOT NULL,
            pnl REAL NOT NULL,
            pnl_pct REAL NOT NULL,
            hold_minutes REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS postmortems (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            loss_cause TEXT NOT NULL,
            sub_cause TEXT,
            analysis_json TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS bot_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()
    log_event("db_initialized", {"db_path": str(db)})


def set_meta_value(key: str, value: str) -> None:
    conn = sqlite3.connect(get_db_path())
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO bot_meta (key, value, updated_at) VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
        """,
        (key, value, now_iso()),
    )
    conn.commit()
    conn.close()


def get_meta_value(key: str) -> Optional[str]:
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT value FROM bot_meta WHERE key = ?", (key,))
    row = cur.fetchone()
    conn.close()
    return str(row["value"]) if row else None


def record_trade(symbol: str, side: str, entry_price: float, stop_loss: float, take_profit: float, rr: float,
                 grade: str, score_total: float, qty: float, decision: Dict[str, Any],
                 snapshot: Dict[str, Any], news: Dict[str, Any]) -> None:
    conn = sqlite3.connect(get_db_path())
    cur = conn.cursor()
    now = now_iso()
    cur.execute(
        """
        INSERT INTO trades (
            symbol, side, entry_time, entry_price, stop_loss, take_profit, rr, grade,
            score_total, qty, status, decision_json, snapshot_json, news_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            symbol, side, now, entry_price, stop_loss, take_profit, rr, grade,
            score_total, qty, "open", json_dump_safe(decision), json_dump_safe(snapshot), json_dump_safe(news), now,
        ),
    )
    trade_id = cur.lastrowid
    conn.commit()
    conn.close()
    log_event("trade_recorded", {"trade_id": trade_id, "symbol": symbol, "side": side, "qty": qty})


def get_latest_open_trade(symbol: str) -> Optional[Dict[str, Any]]:
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM trades WHERE symbol = ? AND status = 'open' ORDER BY id DESC LIMIT 1", (symbol,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def close_trade_record(trade_id: int) -> None:
    conn = sqlite3.connect(get_db_path())
    cur = conn.cursor()
    cur.execute("UPDATE trades SET status='closed' WHERE id=?", (trade_id,))
    conn.commit()
    conn.close()


def record_exit(trade: Dict[str, Any], exit_price: float, exit_reason: str) -> Dict[str, Any]:
    entry_price = safe_float(trade.get("entry_price"))
    qty = safe_float(trade.get("qty"), 0.0)
    side = str(trade.get("side", "")).lower()
    if side == "long":
        pnl = (exit_price - entry_price) * qty
        pnl_pct = ((exit_price - entry_price) / entry_price * 100) if entry_price else 0.0
    else:
        pnl = (entry_price - exit_price) * qty
        pnl_pct = ((entry_price - exit_price) / entry_price * 100) if entry_price else 0.0
    try:
        entry_dt = datetime.fromisoformat(str(trade.get("entry_time")))
    except Exception:
        entry_dt = now_utc()
    hold_minutes = max(0.0, (now_utc() - entry_dt).total_seconds() / 60.0)
    conn = sqlite3.connect(get_db_path())
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO exits (trade_id, symbol, side, exit_time, exit_price, exit_reason, pnl, pnl_pct, hold_minutes, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (int(trade["id"]), trade["symbol"], trade["side"], now_iso(), exit_price, exit_reason, pnl, pnl_pct, hold_minutes, now_iso()),
    )
    conn.commit()
    conn.close()
    close_trade_record(int(trade["id"]))
    result = {
        "trade_id": int(trade["id"]),
        "symbol": trade["symbol"],
        "side": trade["side"],
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "hold_minutes": hold_minutes,
    }
    log_event("trade_exit_recorded", result)
    return result


def classify_loss_cause(trade: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    try:
        snapshot = json.loads(trade.get("snapshot_json") or "{}")
    except Exception:
        snapshot = {}
    try:
        news = json.loads(trade.get("news_json") or "{}")
    except Exception:
        news = {}
    tf = snapshot.get("timeframes", {}) if isinstance(snapshot, dict) else {}
    t15 = tf.get("15m", {}) if isinstance(tf, dict) else {}
    t1h = tf.get("1h", {}) if isinstance(tf, dict) else {}
    t4h = tf.get("4h", {}) if isinstance(tf, dict) else {}
    t1d = tf.get("1d", {}) if isinstance(tf, dict) else {}
    action = str(trade.get("side", "")).lower()
    htf_bias = str(snapshot.get("alignment", {}).get("higher_tf_bias", "mixed")) if isinstance(snapshot, dict) else "mixed"
    news_bias = str(news.get("bias", "neutral"))
    news_conf = safe_float(news.get("confidence"), 0.5)
    rr = safe_float(trade.get("rr"), 0.0)
    bb_pos_15 = safe_float(t15.get("bb_pos"), 0.5)
    rsi_15 = safe_float(t15.get("rsi"), 50)
    rsi_1h = safe_float(t1h.get("rsi"), 50)
    ema_stack_1h = str(t1h.get("ema_stack", "mixed"))

    cause = "unknown"
    sub = ""
    if htf_bias == "mixed" or str(t4h.get("bias", "mixed")) == "mixed" or str(t1d.get("bias", "mixed")) == "mixed":
        cause = "htf_misalignment"
        sub = "상위 추세 정렬이 약하거나 혼조였습니다."
    elif action == "short" and bb_pos_15 < 0.15:
        cause = "late_entry"
        sub = "15분봉 하단 추격 숏 성격이 강했습니다."
    elif action == "long" and bb_pos_15 > 0.85:
        cause = "late_entry"
        sub = "15분봉 상단 추격 롱 성격이 강했습니다."
    elif action == "short" and (ema_stack_1h != "bearish" or rsi_1h < 30 or rsi_15 < 25):
        cause = "weak_trigger"
        sub = "1시간봉 보조 확인이 약하거나 이미 과도하게 눌린 자리였습니다."
    elif action == "long" and (ema_stack_1h != "bullish" or rsi_1h > 70 or rsi_15 > 75):
        cause = "weak_trigger"
        sub = "1시간봉 보조 확인이 약하거나 이미 과도하게 오른 자리였습니다."
    elif action == "short" and news_bias == "bullish":
        cause = "news_conflict"
        sub = "뉴스 방향이 숏과 반대였습니다."
    elif action == "long" and news_bias == "bearish":
        cause = "news_conflict"
        sub = "뉴스 방향이 롱과 반대였습니다."
    elif news_conf < 0.45:
        cause = "low_news_conviction"
        sub = "뉴스 신뢰도가 낮았습니다."
    elif rr < 1.5:
        cause = "poor_rr"
        sub = "손익비가 낮았습니다."
    else:
        cause = "stop_too_tight"
        sub = "손절 폭이 너무 타이트했거나 변동성에 긁혔을 가능성이 있습니다."

    analysis = {
        "rr": rr,
        "htf_bias": htf_bias,
        "news_bias": news_bias,
        "news_confidence": news_conf,
        "bb_pos_15m": bb_pos_15,
        "rsi_15m": rsi_15,
        "rsi_1h": rsi_1h,
        "ema_stack_1h": ema_stack_1h,
    }
    return cause, sub, analysis


def record_postmortem(trade: Dict[str, Any], exit_row: Dict[str, Any]) -> None:
    if str(exit_row.get("exit_reason")) != "stop_loss":
        log_event("postmortem_skipped", {"trade_id": trade.get("id"), "reason": "not_stop_loss"})
        return
    cause, sub, analysis = classify_loss_cause(trade)
    conn = sqlite3.connect(get_db_path())
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO postmortems (trade_id, symbol, side, loss_cause, sub_cause, analysis_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (int(trade["id"]), trade["symbol"], trade["side"], cause, sub, json_dump_safe(analysis), now_iso()),
    )
    conn.commit()
    conn.close()
    log_event("postmortem_recorded", {"trade_id": int(trade["id"]), "loss_cause": cause, "sub_cause": sub})


# =========================
# Telegram helpers
# =========================
def send_telegram_message_raw(token: str, chat_id: str, text: str, disable_preview: bool = True) -> None:
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "disable_web_page_preview": disable_preview}
    resp = requests.post(url, json=payload, timeout=20)
    if resp.status_code >= 400:
        raise RuntimeError(f"Telegram HTTP {resp.status_code}: {resp.text}")


def send_main_telegram(text: str) -> None:
    if not CONFIG.telegram_main_enabled:
        return
    try:
        send_telegram_message_raw(CONFIG.telegram_main_bot_token, CONFIG.telegram_main_chat_id, text, CONFIG.telegram_main_disable_web_preview)
    except Exception as e:
        log_event("telegram_send_error", {"scope": "main", "error": str(e)})


def send_private_telegram(text: str) -> None:
    if not CONFIG.telegram_private_enabled:
        return
    try:
        send_telegram_message_raw(CONFIG.telegram_private_bot_token, CONFIG.telegram_private_chat_id, text, CONFIG.telegram_private_disable_web_preview)
    except Exception as e:
        log_event("telegram_send_error", {"scope": "private", "error": str(e)})


def get_periodic_notice_text() -> str:
    return """📢 JBOT 안내

🎁 바이낸스 20% 수수료 할인
binance.com/register?ref=22079335

JBOT은 OpenAI 기반 AI 분석을 통해
비트코인 시장의 흐름과 핵심 매매 관점을
15분 단위로 24시간 공유합니다.

[관점 등급 안내]
A급 : 가장 신뢰도 높은 매매 자리
B급 : 진입 가능하지만 주의가 필요한 자리
C급 : 분석은 가능하나 실전 진입은 신중해야 하는 자리
D급 : 진입보다 관망이 우선인 자리

A~C급 : 진입가 / 익절가 / 손절가 제공
D급 : 관망

[유의사항]
※ 모든 투자의 책임은 투자자 본인에게 있습니다.
※ 본 채널의 내용은 투자 권유가 아니며,
   투자 판단과 책임은 전적으로 본인에게 있습니다.
※ 제공 정보는 작성 시점 기준 자료를 바탕으로 하며,
   정확성, 완전성, 최신성을 보장하지 않습니다.
※ 정보에는 오류 또는 누락이 있을 수 있으므로,
   이를 절대적인 투자 판단 근거로 삼아서는 안 됩니다."""


def current_notice_slot() -> str:
    local_now = get_local_now()
    minute_slot = 0 if local_now.minute < 30 else 30
    slot_dt = local_now.replace(minute=minute_slot, second=0, microsecond=0)
    return slot_dt.strftime("%Y-%m-%dT%H:%M")


def maybe_send_periodic_notice() -> None:
    if not CONFIG.telegram_main_enabled or not CONFIG.telegram_main_send_notice:
        return
    local_now = get_local_now()
    if local_now.minute not in (0, 30):
        return
    slot_key = current_notice_slot()
    if get_meta_value("periodic_notice_last_slot") == slot_key:
        return
    send_main_telegram(get_periodic_notice_text())
    set_meta_value("periodic_notice_last_slot", slot_key)
    log_event("periodic_notice_sent", {"slot": slot_key})


# =========================
# OpenAI Responses client
# =========================
class OpenAIResponsesClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.url = "https://api.openai.com/v1/responses"
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })

    @staticmethod
    def _extract_text(resp_json: Dict[str, Any]) -> str:
        if isinstance(resp_json.get("output_text"), str) and resp_json["output_text"].strip():
            return resp_json["output_text"].strip()
        texts: List[str] = []
        for item in resp_json.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    texts.append(content.get("text", ""))
        return "\n".join(t for t in texts if t).strip()

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        resp = self.session.post(self.url, json=payload, timeout=CONFIG.openai_timeout_sec)
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenAI HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    def news_bias(self, current_price: float) -> Dict[str, Any]:
        schema = {
            "type": "object",
            "properties": {
                "bias": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
                "confidence": {"type": "number"},
                "summary": {"type": "string"},
                "headline_drivers": {"type": "array", "items": {"type": "string"}, "minItems": 0, "maxItems": 6},
                "equities_tone": {"type": "string", "enum": ["risk_on", "risk_off", "mixed"]},
                "macro_tone": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
                "etf_flow_tone": {"type": "string", "enum": ["bullish", "bearish", "neutral", "unknown"]},
                "final_filter": {"type": "string", "enum": ["supports_longs", "supports_shorts", "neutral"]},
                "stale_after_minutes": {"type": "integer"},
            },
            "required": ["bias", "confidence", "summary", "headline_drivers", "equities_tone", "macro_tone", "etf_flow_tone", "final_filter", "stale_after_minutes"],
            "additionalProperties": False,
        }
        payload = {
            "model": CONFIG.openai_model,
            "store": False,
            "tools": [{"type": "web_search_preview"}],
            "input": [
                {"role": "system", "content": "You are a BTC macro/news filter for an automated futures trading system. Search the latest relevant information with priority on Reuters, official releases, major financial outlets, and primary ETF flow dashboards. Focus on the last 24 hours, but include still-relevant developments from the last 72 hours if needed. Return only the requested JSON."},
                {"role": "user", "content": f"Current BTCUSDT price is approximately {current_price}. Evaluate short-term BTC bias for the next several hours. Use macro, ETF flow, major crypto catalysts, equities tone, Treasury yields, dollar, and geopolitical risk. If evidence is mixed, return neutral."},
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "news_signal",
                    "schema": schema,
                    "strict": True,
                }
            },
        }
        resp = self._post(payload)
        return json.loads(self._extract_text(resp))

    def trade_decision(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        schema = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["long", "short", "flat"]},
                "grade": {"type": "string", "enum": ["A", "B", "C", "D"]},
                "confidence": {"type": "number"},
                "entry": {"type": ["number", "null"]},
                "stop_loss": {"type": ["number", "null"]},
                "take_profit": {"type": ["number", "null"]},
                "risk_reward": {"type": ["number", "null"]},
                "rationale": {"type": "string"},
                "telegram_summary_kr": {"type": "string"},
                "telegram_summary_en": {"type": "string"},
            },
            "required": ["action", "grade", "confidence", "entry", "stop_loss", "take_profit", "risk_reward", "rationale", "telegram_summary_kr", "telegram_summary_en"],
            "additionalProperties": False,
        }
        payload = {
            "model": CONFIG.openai_model,
            "store": False,
            "input": [
                {"role": "system", "content": (
                    "You are a BTCUSDT futures analyst. Use this hierarchy: 1d+4h define the big direction, 15m is the main trigger, 1h is confirmation only, and news/macro is the final filter. "
                    "The user wants detailed but concise trading briefings. Explain 15m trigger quality, 1h confirmation quality, Bollinger position, RSI/MACD momentum, and whether news supports or conflicts with the idea. "
                    "A and B are executable quality, C is alert-only, D is stand-aside. Return JSON only."
                )},
                {"role": "user", "content": f"Snapshot JSON: {json.dumps(snapshot, ensure_ascii=False)}"},
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "trade_decision",
                    "schema": schema,
                    "strict": True,
                }
            },
        }
        resp = self._post(payload)
        return json.loads(self._extract_text(resp))


# =========================
# Binance client
# =========================
class BinanceFuturesClient:
    def __init__(self, api_key: str, api_secret: str, testnet: bool = False):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = "https://testnet.binancefuture.com" if testnet else "https://fapi.binance.com"
        self.session = requests.Session()
        self.session.headers.update({"X-MBX-APIKEY": self.api_key})
        self.time_offset_ms = 0

    def _current_timestamp_ms(self) -> int:
        return int(time.time() * 1000) + self.time_offset_ms

    @staticmethod
    def _normalize_params(params: Dict[str, Any]) -> List[Tuple[str, str]]:
        normalized: List[Tuple[str, str]] = []
        for key, value in params.items():
            if value is None:
                continue
            if isinstance(value, bool):
                value = "true" if value else "false"
            normalized.append((str(key), str(value)))
        return normalized

    def _encode_params(self, params: Dict[str, Any]) -> str:
        return urlencode(self._normalize_params(params), doseq=True, quote_via=quote, safe="")

    def _signed_payload(self, params: Dict[str, Any]) -> str:
        payload = self._encode_params(params)
        signature = hmac.new(self.api_secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}&signature={signature}" if payload else f"signature={signature}"

    def sync_server_time(self) -> None:
        local_before = int(time.time() * 1000)
        resp = self.session.get(f"{self.base_url}/fapi/v1/time", timeout=CONFIG.binance_timeout_sec)
        resp.raise_for_status()
        server_time = resp.json()["serverTime"]
        local_after = int(time.time() * 1000)
        midpoint = (local_before + local_after) // 2
        self.time_offset_ms = server_time - midpoint
        log_event("binance_time_sync", {
            "server_time": server_time,
            "local_before": local_before,
            "local_after": local_after,
            "offset_ms": self.time_offset_ms,
        })

    def _request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None, signed: bool = False) -> Any:
        method = method.upper()
        base_url = f"{self.base_url}{path}"

        for attempt in range(2):
            request_params = dict(params or {})
            if signed:
                request_params.setdefault("timestamp", self._current_timestamp_ms())
                request_params.setdefault("recvWindow", 5000)
                encoded_payload = self._signed_payload(request_params)
            else:
                encoded_payload = self._encode_params(request_params)

            request_url = base_url
            request_data = None
            request_headers = None
            if method in {"GET", "DELETE"}:
                if encoded_payload:
                    request_url = f"{base_url}?{encoded_payload}"
            else:
                request_data = encoded_payload
                request_headers = {"Content-Type": "application/x-www-form-urlencoded"}

            resp = self.session.request(
                method=method,
                url=request_url,
                data=request_data,
                headers=request_headers,
                timeout=CONFIG.binance_timeout_sec,
            )

            if resp.status_code < 400:
                data = resp.json()
                if isinstance(data, dict) and data.get("code") not in (None, 200, "200"):
                    raise RuntimeError(f"Binance API error: {data}")
                return data

            text = resp.text
            if signed and resp.status_code == 400 and '"code":-1021' in text and attempt == 0:
                self.sync_server_time()
                continue
            raise RuntimeError(f"Binance HTTP {resp.status_code}: {text}")

        raise RuntimeError("Binance request retry exhausted")

    def exchange_info(self) -> Dict[str, Any]:
        return self._request("GET", "/fapi/v1/exchangeInfo")

    def klines(self, symbol: str, interval: str, limit: int = 500) -> list:
        return self._request("GET", "/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})

    def account(self) -> Dict[str, Any]:
        return self._request("GET", "/fapi/v3/account", signed=True)

    def position_risk(self, symbol: Optional[str] = None) -> list:
        params = {"symbol": symbol} if symbol else {}
        return self._request("GET", "/fapi/v3/positionRisk", params=params, signed=True)

    def open_orders(self, symbol: Optional[str] = None) -> list:
        params = {"symbol": symbol} if symbol else {}
        return self._request("GET", "/fapi/v1/openOrders", params=params, signed=True)

    def user_trades(self, symbol: str, limit: int = 100) -> list:
        return self._request("GET", "/fapi/v1/userTrades", params={"symbol": symbol, "limit": limit}, signed=True)

    def cancel_all_open_orders(self, symbol: str) -> Any:
        return self._request("DELETE", "/fapi/v1/allOpenOrders", params={"symbol": symbol}, signed=True)

    def set_leverage(self, symbol: str, leverage: int) -> Dict[str, Any]:
        return self._request("POST", "/fapi/v1/leverage", params={"symbol": symbol, "leverage": leverage}, signed=True)

    def set_margin_type(self, symbol: str, margin_type: str = "ISOLATED") -> Dict[str, Any]:
        return self._request("POST", "/fapi/v1/marginType", params={"symbol": symbol, "marginType": margin_type}, signed=True)

    def new_order(self, **params: Any) -> Dict[str, Any]:
        return self._request("POST", "/fapi/v1/order", params=params, signed=True)


# =========================
# Indicators / snapshot
# =========================
def klines_to_df(rows: List[List[Any]]) -> pd.DataFrame:
    cols = ["open_time","open","high","low","close","volume","close_time","quote_asset_volume","num_trades","taker_buy_base","taker_buy_quote","ignore"]
    df = pd.DataFrame(rows, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["ema60"] = out["close"].ewm(span=60, adjust=False).mean()
    out["ema120"] = out["close"].ewm(span=120, adjust=False).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi14"] = (100 - (100 / (1 + rs))).fillna(50)

    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    ma = out["close"].rolling(CONFIG.bb_length).mean()
    std = out["close"].rolling(CONFIG.bb_length).std(ddof=0)
    out["bb_mid"] = ma
    out["bb_upper"] = ma + (CONFIG.bb_stddev * std)
    out["bb_lower"] = ma - (CONFIG.bb_stddev * std)
    band_width = (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)
    out["bb_pos"] = ((out["close"] - out["bb_lower"]) / band_width).clip(0, 1).fillna(0.5)

    prev_close = out["close"].shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    out["atr14"] = tr.rolling(14).mean()
    out["vol_ma20"] = out["volume"].rolling(20).mean()
    out["volume_ratio"] = (out["volume"] / out["vol_ma20"].replace(0, np.nan)).fillna(1.0)
    return out


def compute_bias(row: pd.Series) -> str:
    c = safe_float(row.get("close"))
    e20 = safe_float(row.get("ema20"))
    e60 = safe_float(row.get("ema60"))
    e120 = safe_float(row.get("ema120"))
    if c > e20 > e60 > e120:
        return "bullish"
    if c < e20 < e60 < e120:
        return "bearish"
    return "mixed"


def compute_ema_stack(row: pd.Series) -> str:
    e20 = safe_float(row.get("ema20"))
    e60 = safe_float(row.get("ema60"))
    e120 = safe_float(row.get("ema120"))
    if e20 > e60 > e120:
        return "bullish"
    if e20 < e60 < e120:
        return "bearish"
    return "mixed"


def timeframe_summary(df: pd.DataFrame) -> Dict[str, Any]:
    row = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else row
    return {
        "close": safe_float(row["close"]),
        "prev_close": safe_float(prev["close"]),
        "bias": compute_bias(row),
        "ema_stack": compute_ema_stack(row),
        "ema20": safe_float(row["ema20"]),
        "ema60": safe_float(row["ema60"]),
        "ema120": safe_float(row["ema120"]),
        "rsi": safe_float(row["rsi14"]),
        "macd_hist": safe_float(row["macd_hist"]),
        "bb_pos": safe_float(row["bb_pos"]),
        "bb_mid": safe_float(row["bb_mid"]),
        "bb_upper": safe_float(row["bb_upper"]),
        "bb_lower": safe_float(row["bb_lower"]),
        "atr": safe_float(row["atr14"]),
        "volume_ratio": safe_float(row["volume_ratio"]),
    }


def load_news_cache() -> Optional[Dict[str, Any]]:
    p = get_news_cache_path()
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_news_cache(news: Dict[str, Any]) -> None:
    p = get_news_cache_path()
    ensure_parent_dir(p)
    p.write_text(json.dumps(news, ensure_ascii=False, indent=2), encoding="utf-8")


def get_news_signal(oa: OpenAIResponsesClient, current_price: float) -> Dict[str, Any]:
    cache = load_news_cache()
    if cache:
        try:
            age = (now_utc() - datetime.fromisoformat(str(cache.get("generated_at")))).total_seconds() / 60.0
            if age <= CONFIG.news_refresh_minutes:
                cache["cache_hit"] = True
                return cache
        except Exception:
            pass
    try:
        news = oa.news_bias(current_price)
        news["generated_at"] = now_iso()
        news["cache_hit"] = False
        save_news_cache(news)
        return news
    except Exception as e:
        fallback = {
            "bias": "neutral",
            "confidence": 0.50,
            "summary": "News search failed, using neutral fallback.",
            "headline_drivers": [],
            "equities_tone": "mixed",
            "macro_tone": "neutral",
            "etf_flow_tone": "unknown",
            "final_filter": "neutral",
            "stale_after_minutes": CONFIG.news_refresh_minutes,
            "generated_at": now_iso(),
            "cache_hit": False,
        }
        log_event("news_filter_fallback", {"reason": "news_search_failed_neutral_fallback", "error": str(e)})
        return fallback


def build_snapshot(binance: BinanceFuturesClient, oa: OpenAIResponsesClient) -> Dict[str, Any]:
    tfs = {}
    for interval in ["15m", "1h", "4h", "1d"]:
        rows = binance.klines(CONFIG.symbol, interval, limit=300)
        tfs[interval] = timeframe_summary(add_indicators(klines_to_df(rows)))

    d1_bias = tfs["1d"]["bias"]
    h4_bias = tfs["4h"]["bias"]
    if d1_bias == "bullish" and h4_bias == "bullish":
        higher_tf_bias = "bullish"
    elif d1_bias == "bearish" and h4_bias == "bearish":
        higher_tf_bias = "bearish"
    else:
        higher_tf_bias = "mixed"

    t15 = tfs["15m"]
    t1h = tfs["1h"]
    if t15["bias"] == "bullish":
        fifteen_ctx = "long_context"
    elif t15["bias"] == "bearish":
        fifteen_ctx = "short_context"
    else:
        fifteen_ctx = "neutral_context"

    if t1h["bias"] == "bullish":
        one_hour_ctx = "long_confirmation"
    elif t1h["bias"] == "bearish":
        one_hour_ctx = "short_confirmation"
    else:
        one_hour_ctx = "neutral_confirmation"

    news = get_news_signal(oa, t15["close"]) if CONFIG.news_filter_enabled else {
        "bias": "neutral", "confidence": 0.5, "summary": "disabled", "headline_drivers": [],
        "equities_tone": "mixed", "macro_tone": "neutral", "etf_flow_tone": "unknown", "final_filter": "neutral", "stale_after_minutes": 0,
    }

    snapshot = {
        "symbol": CONFIG.symbol,
        "current_price": t15["close"],
        "timeframes": tfs,
        "alignment": {
            "higher_tf_bias": higher_tf_bias,
            "fifteen_min_trigger_context": fifteen_ctx,
            "one_hour_confirmation_context": one_hour_ctx,
            "timing_confirmation_timeframe": "15m",
            "confirmation_timeframe": "1h",
        },
        "news_filter": news,
        "bb_length": CONFIG.bb_length,
        "bb_stddev": CONFIG.bb_stddev,
    }
    return snapshot


# =========================
# Scoring / decision shaping
# =========================
def score_htf_alignment(snapshot: Dict[str, Any], action: str) -> float:
    align = snapshot["alignment"]["higher_tf_bias"]
    if action == "short" and align == "bearish":
        return CONFIG.score_weight_htf
    if action == "long" and align == "bullish":
        return CONFIG.score_weight_htf
    if align == "mixed":
        return CONFIG.score_weight_htf * 0.35
    return 0.0


def score_15m_trigger(snapshot: Dict[str, Any], action: str) -> float:
    t15 = snapshot["timeframes"]["15m"]
    bias = str(t15.get("bias", "mixed"))
    ema_stack = str(t15.get("ema_stack", "mixed"))
    rsi = safe_float(t15.get("rsi"), 50)
    macd_hist = safe_float(t15.get("macd_hist"), 0)
    close_ = safe_float(t15.get("close"))
    bb_mid = safe_float(t15.get("bb_mid"))
    e20 = safe_float(t15.get("ema20"))
    score = 0.0
    if action == "short":
        if bias == "bearish": score += 9
        if ema_stack == "bearish": score += 6
        if close_ < e20: score += 4
        if close_ < bb_mid: score += 3
        if macd_hist < 0: score += 2
        if 30 <= rsi <= 58: score += 1
    elif action == "long":
        if bias == "bullish": score += 9
        if ema_stack == "bullish": score += 6
        if close_ > e20: score += 4
        if close_ > bb_mid: score += 3
        if macd_hist > 0: score += 2
        if 42 <= rsi <= 70: score += 1
    return min(CONFIG.score_weight_15m, score)


def score_1h_confirmation(snapshot: Dict[str, Any], action: str) -> float:
    t1h = snapshot["timeframes"]["1h"]
    bias = str(t1h.get("bias", "mixed"))
    ema_stack = str(t1h.get("ema_stack", "mixed"))
    close_ = safe_float(t1h.get("close"))
    prev_close = safe_float(t1h.get("prev_close"))
    bb_mid = safe_float(t1h.get("bb_mid"))
    e20 = safe_float(t1h.get("ema20"))
    macd_hist = safe_float(t1h.get("macd_hist"))
    score = 0.0
    if action == "short":
        if bias == "bearish": score += 8
        if ema_stack == "bearish": score += 7
        if close_ < e20: score += 4
        if close_ < bb_mid: score += 3
        if macd_hist < 0: score += 2
        if close_ <= prev_close: score += 1
    elif action == "long":
        if bias == "bullish": score += 8
        if ema_stack == "bullish": score += 7
        if close_ > e20: score += 4
        if close_ > bb_mid: score += 3
        if macd_hist > 0: score += 2
        if close_ >= prev_close: score += 1
    return min(CONFIG.score_weight_1h, score)


def score_news_alignment(snapshot: Dict[str, Any], action: str) -> float:
    news = snapshot["news_filter"]
    bias = str(news.get("bias", "neutral"))
    conf = safe_float(news.get("confidence"), 0.5)
    if bias == "neutral":
        return CONFIG.score_weight_news * 0.6
    if action == "short" and bias == "bearish":
        return CONFIG.score_weight_news * max(0.7, conf)
    if action == "long" and bias == "bullish":
        return CONFIG.score_weight_news * max(0.7, conf)
    return CONFIG.score_weight_news * 0.15


def score_rr_structure(decision: Dict[str, Any]) -> float:
    rr = safe_float(decision.get("risk_reward"), 0.0)
    if rr >= 2.0:
        return CONFIG.score_weight_rr
    if rr >= 1.8:
        return CONFIG.score_weight_rr * 0.85
    if rr >= 1.5:
        return CONFIG.score_weight_rr * 0.60
    return CONFIG.score_weight_rr * 0.20


def grade_from_score(total: float) -> str:
    if total >= 85:
        return "A"
    if total >= 70:
        return "B"
    if total >= 55:
        return "C"
    return "D"


def apply_scorecard(snapshot: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
    action = decision.get("action", "flat")
    if action not in ("long", "short"):
        decision["score_total"] = 0.0
        decision["score_breakdown"] = {"htf_alignment": 0, "15m_trigger": 0, "1h_confirmation": 0, "news_alignment": 0, "rr_structure": 0}
        decision["grade"] = "D"
        decision["action"] = "flat"
        return decision
    breakdown = {
        "htf_alignment": score_htf_alignment(snapshot, action),
        "15m_trigger": score_15m_trigger(snapshot, action),
        "1h_confirmation": score_1h_confirmation(snapshot, action),
        "news_alignment": score_news_alignment(snapshot, action),
        "rr_structure": score_rr_structure(decision),
    }
    total = round(sum(breakdown.values()), 2)
    grade = grade_from_score(total)
    decision["score_total"] = total
    decision["score_breakdown"] = breakdown
    decision["grade"] = grade
    if grade == "D":
        decision["action"] = "flat"
    log_event("decision_scorecard", {"action": action, "score_total": total, "score_breakdown": breakdown, "grade": grade})
    return decision


# =========================
# Labels / messages
# =========================
def confidence_to_level(conf: float) -> str:
    if conf >= 0.75: return "상"
    if conf >= 0.60: return "중"
    return "하"


def confidence_to_level_en(conf: float) -> str:
    if conf >= 0.75: return "High"
    if conf >= 0.60: return "Medium"
    return "Low"


def side_label_kr(action: str) -> str:
    return {"long": "롱", "short": "숏", "flat": "관망"}.get(action, action)


def side_label_en(action: str) -> str:
    return {"long": "LONG", "short": "SHORT", "flat": "STAND ASIDE"}.get(action, action.upper())


def trend_label_kr(bias: str) -> str:
    return {"bullish": "상방 우세", "bearish": "하방 우세", "mixed": "혼조"}.get(bias, bias)


def trend_label_en(bias: str) -> str:
    return {"bullish": "Bullish", "bearish": "Bearish", "mixed": "Mixed"}.get(bias, bias)


def zone_label_kr(action: str) -> str:
    if action == "long": return "롱 가능 구간"
    if action == "short": return "숏 가능 구간"
    return "중립 구간"


def zone_label_en(action: str) -> str:
    if action == "long": return "Long possible zone"
    if action == "short": return "Short possible zone"
    return "Neutral zone"


def grade_emoji(grade: str) -> str:
    return {"A": "🟢", "B": "🟡", "C": "⚪", "D": "⚪"}.get(grade, "⚪")


def build_cycle_telegram_message(decision: Dict[str, Any], snapshot: Dict[str, Any], existing_position: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    action = decision.get("action", "flat")
    grade = decision.get("grade", "D")
    news_conf = safe_float(snapshot.get("news_filter", {}).get("confidence"), 0.5)
    model_conf = safe_float(decision.get("confidence"), 0.5)
    current_price = safe_float(snapshot.get("current_price"), 0.0)
    trend = trend_label_kr(snapshot.get("alignment", {}).get("higher_tf_bias", "mixed"))
    trend_en = trend_label_en(snapshot.get("alignment", {}).get("higher_tf_bias", "mixed"))
    icon = grade_emoji(grade)

    kr_lines = [
        f"{icon} BTC 자동 브리핑",
        "",
        f"현재가: {current_price:,.1f}",
        f"추세: {trend}",
        f"15분봉: {zone_label_kr(action)}",
        f"1시간봉: {zone_label_kr(action)}",
        f"뉴스 신뢰도: {confidence_to_level(news_conf)}",
        "",
        f"AI 판단: {side_label_kr(action)} / {grade}급 / 신뢰도 {confidence_to_level(model_conf)}",
        "",
        str(decision.get("telegram_summary_kr", "")).strip(),
    ]
    en_lines = [
        f"{icon} BTC Auto Briefing",
        "",
        f"Price: {current_price:,.1f}",
        f"Trend: {trend_en}",
        f"15m: {zone_label_en(action)}",
        f"1H: {zone_label_en(action)}",
        f"News Confidence: {confidence_to_level_en(news_conf)}",
        "",
        f"AI Decision: {side_label_en(action)} / Grade {grade} / Confidence {confidence_to_level_en(model_conf)}",
        "",
        str(decision.get("telegram_summary_en", "")).strip(),
    ]

    entry = decision.get("entry")
    sl = decision.get("stop_loss")
    tp = decision.get("take_profit")
    rr = decision.get("risk_reward")
    if entry is not None and sl is not None and tp is not None and rr is not None:
        kr_lines += ["", f"진입가: {safe_float(entry):,.1f}", f"손절가: {safe_float(sl):,.1f}", f"익절가: {safe_float(tp):,.1f}", f"RR: {safe_float(rr):.2f}"]
        en_lines += ["", f"Entry: {safe_float(entry):,.1f}", f"Stop Loss: {safe_float(sl):,.1f}", f"Take Profit: {safe_float(tp):,.1f}", f"RR: {safe_float(rr):.2f}"]

    if existing_position is not None:
        kr_lines += ["", "⛔ 신규진입 건너뜀"]
        en_lines += ["", "⛔ New entry skipped"]
    else:
        if action in ("long", "short") and grade in ("A", "B"):
            kr_lines += ["", "✅ 자동 주문 실행"]
            en_lines += ["", "✅ Auto order executed"]
        else:
            kr_lines += ["", "🚫 자동 주문 없음"]
            en_lines += ["", "🚫 No auto order"]
    return "\n".join(kr_lines).strip(), "\n".join(en_lines).strip()


def send_cycle_telegram(decision: Dict[str, Any], snapshot: Dict[str, Any], existing_position: Optional[Dict[str, Any]] = None) -> None:
    if not CONFIG.telegram_main_enabled or not CONFIG.telegram_main_send_cycle:
        return
    kr, en = build_cycle_telegram_message(decision, snapshot, existing_position)
    lang = CONFIG.telegram_main_message_language
    text = kr if lang == "kr" else en if lang == "en" else kr + "\n\n--------------------\n\n" + en
    send_main_telegram(text)


# =========================
# Trade helpers
# =========================
def get_symbol_filters(exchange_info: Dict[str, Any], symbol: str) -> Dict[str, Any]:
    for s in exchange_info.get("symbols", []):
        if s.get("symbol") == symbol:
            filters = {f["filterType"]: f for f in s.get("filters", [])}
            return {
                "price_tick": float(filters.get("PRICE_FILTER", {}).get("tickSize", 0.1)),
                "qty_step": float(filters.get("LOT_SIZE", {}).get("stepSize", 0.001)),
                "min_qty": float(filters.get("LOT_SIZE", {}).get("minQty", 0.001)),
            }
    return {"price_tick": 0.1, "qty_step": 0.001, "min_qty": 0.001}


def round_to_step(v: float, step: float) -> float:
    if step <= 0:
        return v
    return math.floor(v / step) * step


def round_to_tick(v: float, tick: float) -> float:
    if tick <= 0:
        return v
    return round(round(v / tick) * tick, 8)


def get_available_balance(account: Dict[str, Any]) -> float:
    return safe_float(account.get("availableBalance"), 0.0)


def get_position_state(position_risk: List[Dict[str, Any]], symbol: str) -> Dict[str, Any]:
    for row in position_risk:
        if row.get("symbol") == symbol:
            amt = safe_float(row.get("positionAmt"), 0.0)
            side = "long" if amt > 0 else "short" if amt < 0 else "flat"
            return {
                "side": side,
                "qty": abs(amt),
                "entry_price": safe_float(row.get("entryPrice"), 0.0),
                "mark_price": safe_float(row.get("markPrice"), 0.0),
                "unrealized_pnl": safe_float(row.get("unRealizedProfit"), 0.0),
            }
    return {"side": "flat", "qty": 0.0, "entry_price": 0.0, "mark_price": 0.0, "unrealized_pnl": 0.0}


def ensure_symbol_trade_settings(binance: BinanceFuturesClient) -> None:
    margin_type = CONFIG.margin_type.upper()
    position = get_position_state(binance.position_risk(CONFIG.symbol), CONFIG.symbol)
    open_orders = binance.open_orders(CONFIG.symbol)
    has_position = position["side"] != "flat" and position["qty"] > 0
    has_open_orders = bool(open_orders)

    if has_position or has_open_orders:
        log_event("trade_settings_skip_existing_state", {
            "symbol": CONFIG.symbol,
            "has_position": has_position,
            "has_open_orders": has_open_orders,
            "position": position,
            "open_orders_count": len(open_orders),
        })
    else:
        try:
            result = binance.set_margin_type(CONFIG.symbol, margin_type)
            log_event("margin_type_set", {"symbol": CONFIG.symbol, "margin_type": margin_type, "result": result})
        except Exception as e:
            msg = str(e)
            if "-4046" in msg:
                log_event("margin_type_already_set", {"symbol": CONFIG.symbol, "margin_type": margin_type})
            elif any(code in msg for code in ["-4047", "-4048", "-4067", "-4068"]):
                log_event("margin_type_change_blocked", {"symbol": CONFIG.symbol, "margin_type": margin_type, "reason": msg})
            else:
                raise

    result = binance.set_leverage(CONFIG.symbol, CONFIG.leverage)
    log_event("leverage_set", {"symbol": CONFIG.symbol, "leverage": CONFIG.leverage, "result": result})


def execute_trade(binance: BinanceFuturesClient, decision: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
    account = binance.account()
    available_balance = get_available_balance(account)
    entry = safe_float(decision.get("entry"))
    stop_loss = safe_float(decision.get("stop_loss"))
    take_profit = safe_float(decision.get("take_profit"))
    side = str(decision.get("action"))
    exchange_info = binance.exchange_info()
    filters = get_symbol_filters(exchange_info, CONFIG.symbol)

    notional = available_balance * CONFIG.position_size_fraction * CONFIG.leverage
    raw_qty = (notional / entry) if entry else 0.0
    qty = max(round_to_step(raw_qty, filters["qty_step"]), filters["min_qty"])

    order_side = "BUY" if side == "long" else "SELL"
    close_side = "SELL" if side == "long" else "BUY"
    entry_order = binance.new_order(symbol=CONFIG.symbol, side=order_side, type="MARKET", quantity=qty)
    stop_order = binance.new_order(symbol=CONFIG.symbol, side=close_side, type="STOP_MARKET", stopPrice=round_to_tick(stop_loss, filters["price_tick"]), closePosition="true", workingType="MARK_PRICE")
    tp_order = binance.new_order(symbol=CONFIG.symbol, side=close_side, type="TAKE_PROFIT_MARKET", stopPrice=round_to_tick(take_profit, filters["price_tick"]), closePosition="true", workingType="MARK_PRICE")
    result = {"entry_order": entry_order, "stop_order": stop_order, "take_profit_order": tp_order, "qty": qty}
    log_event("execution_result", result)
    record_trade(CONFIG.symbol, side, entry, stop_loss, take_profit, safe_float(decision.get("risk_reward")), str(decision.get("grade", "NA")), safe_float(decision.get("score_total", 0.0)), qty, decision, snapshot, snapshot.get("news_filter", {}))
    return result


def detect_exit_from_user_trades(binance: BinanceFuturesClient, trade: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    try:
        rows = binance.user_trades(CONFIG.symbol, limit=50)
    except Exception as e:
        log_event("user_trades_fetch_error", {"error": str(e)})
        return None, None
    qty = safe_float(trade.get("qty"), 0.0)
    if qty <= 0:
        return None, None
    try:
        entry_dt = datetime.fromisoformat(str(trade.get("entry_time")))
    except Exception:
        entry_dt = now_utc() - timedelta(days=2)
    relevant = []
    for r in rows:
        ts = datetime.fromtimestamp(safe_float(r.get("time"), 0) / 1000, tz=timezone.utc)
        if ts >= entry_dt - timedelta(seconds=5):
            relevant.append(r)
    if not relevant:
        return None, None
    price_sum = 0.0
    qty_sum = 0.0
    for r in relevant[-10:]:
        p = safe_float(r.get("price"), 0)
        q = safe_float(r.get("qty"), 0)
        price_sum += p * q
        qty_sum += q
    if qty_sum <= 0:
        return None, None
    avg_exit = price_sum / qty_sum
    sl = safe_float(trade.get("stop_loss"))
    tp = safe_float(trade.get("take_profit"))
    reason = "stop_loss" if abs(avg_exit - sl) <= abs(avg_exit - tp) else "take_profit"
    return avg_exit, reason


def maybe_send_stoploss_postmortem(trade: Dict[str, Any], exit_row: Dict[str, Any]) -> None:
    if not CONFIG.telegram_private_enabled or not CONFIG.telegram_private_send_stoploss_postmortem:
        return
    if str(exit_row.get("exit_reason")) != "stop_loss":
        return
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM postmortems WHERE trade_id = ? ORDER BY id DESC LIMIT 1", (int(trade["id"]),))
    row = cur.fetchone()
    conn.close()
    if not row:
        return
    pm = dict(row)
    cause_map_kr = {
        "htf_misalignment": "상위 추세 정렬 약함", "weak_trigger": "15분/1시간 트리거 약함", "late_entry": "추격 진입",
        "news_conflict": "뉴스 방향 충돌", "low_news_conviction": "뉴스 신뢰도 낮음", "poor_rr": "손익비 불량",
        "stop_too_tight": "손절 폭 과도하게 타이트", "unknown": "원인 미분류",
    }
    cause_map_en = {
        "htf_misalignment": "weak higher-timeframe alignment", "weak_trigger": "weak trigger", "late_entry": "late / chase entry",
        "news_conflict": "news conflict", "low_news_conviction": "low news conviction", "poor_rr": "poor risk-reward",
        "stop_too_tight": "stop too tight", "unknown": "unknown",
    }
    side = str(trade.get("side", "")).lower()
    kr = (
        f"🧾 손절 복기\n\n심볼: {trade.get('symbol')}\n방향: {'롱' if side == 'long' else '숏'}\n"
        f"진입가: {safe_float(trade.get('entry_price')):,.1f}\n손절가: {safe_float(trade.get('stop_loss')):,.1f}\n"
        f"익절가: {safe_float(trade.get('take_profit')):,.1f}\nRR: {safe_float(trade.get('rr')):.2f}\n\n"
        f"원인 분류: {cause_map_kr.get(str(pm.get('loss_cause')), str(pm.get('loss_cause')))}\n세부 판단: {pm.get('sub_cause') or '세부 내용 없음'}"
    )
    en = (
        f"🧾 Stop-Loss Postmortem\n\nSymbol: {trade.get('symbol')}\nSide: {'LONG' if side == 'long' else 'SHORT'}\n"
        f"Entry: {safe_float(trade.get('entry_price')):,.1f}\nStop: {safe_float(trade.get('stop_loss')):,.1f}\n"
        f"Take Profit: {safe_float(trade.get('take_profit')):,.1f}\nRR: {safe_float(trade.get('rr')):.2f}\n\n"
        f"Cause: {cause_map_en.get(str(pm.get('loss_cause')), str(pm.get('loss_cause')))}\nDetail: {pm.get('sub_cause') or 'N/A'}"
    )
    lang = CONFIG.telegram_private_message_language
    text = kr if lang == "kr" else en if lang == "en" else kr + "\n\n--------------------\n\n" + en
    send_private_telegram(text)


def weekly_report_key(dt_local: datetime) -> str:
    iso = dt_local.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def build_weekly_report() -> Optional[Tuple[str, str]]:
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    since = (now_utc() - timedelta(days=CONFIG.weekly_report_lookback_days)).isoformat()
    cur.execute("SELECT * FROM exits WHERE exit_time >= ? ORDER BY exit_time DESC", (since,))
    exits = [dict(r) for r in cur.fetchall()]
    if not exits:
        conn.close()
        return None
    trade_ids = [e["trade_id"] for e in exits]
    qmarks = ",".join(["?"] * len(trade_ids)) if trade_ids else "0"
    cur.execute(f"SELECT id, grade FROM trades WHERE id IN ({qmarks})", trade_ids)
    grade_map = {int(r["id"]): str(r["grade"]) for r in cur.fetchall()}
    cur.execute("SELECT loss_cause FROM postmortems WHERE created_at >= ?", (since,))
    pms = [dict(r) for r in cur.fetchall()]
    conn.close()

    total = len(exits)
    wins = sum(1 for e in exits if str(e["exit_reason"]) == "take_profit")
    losses = sum(1 for e in exits if str(e["exit_reason"]) == "stop_loss")
    win_rate = (wins / total * 100) if total else 0.0
    avg_pnl_pct = sum(safe_float(e.get("pnl_pct"), 0.0) for e in exits) / total if total else 0.0
    avg_hold = sum(safe_float(e.get("hold_minutes"), 0.0) for e in exits) / total if total else 0.0
    grades = {"A": 0, "B": 0, "C": 0, "D": 0}
    for e in exits:
        g = grade_map.get(int(e["trade_id"]), "D")
        grades[g] = grades.get(g, 0) + 1
    cause_kr = {"htf_misalignment": "상위 추세 정렬 약함", "weak_trigger": "15분/1시간 트리거 약함", "late_entry": "추격 진입", "news_conflict": "뉴스 방향 충돌", "low_news_conviction": "뉴스 신뢰도 낮음", "poor_rr": "손익비 불량", "stop_too_tight": "손절 폭 과도하게 타이트", "unknown": "원인 미분류"}
    cause_en = {"htf_misalignment": "weak higher-timeframe alignment", "weak_trigger": "weak trigger", "late_entry": "late / chase entry", "news_conflict": "news conflict", "low_news_conviction": "low news conviction", "poor_rr": "poor risk-reward", "stop_too_tight": "stop too tight", "unknown": "unknown"}
    counts: Dict[str, int] = {}
    for pm in pms:
        c = str(pm.get("loss_cause", "unknown"))
        counts[c] = counts.get(c, 0) + 1
    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:3]
    top_kr = [f"{i}) {cause_kr.get(c, c)} - {n}건" for i, (c, n) in enumerate(top, 1)]
    top_en = [f"{i}) {cause_en.get(c, c)} - {n}" for i, (c, n) in enumerate(top, 1)]
    kr = (
        f"📊 주간 손절 복기 리포트\n기간: 최근 {CONFIG.weekly_report_lookback_days}일\n종료 거래: {total}건\n익절: {wins} / 손절: {losses}\n"
        f"승률: {win_rate:.1f}%\n평균 손익률: {avg_pnl_pct:.2f}%\n평균 보유시간: {avg_hold:.1f}분\n\n"
        f"등급별 종료: A {grades['A']} / B {grades['B']} / C {grades['C']} / D {grades['D']}\n\n손절 원인 TOP3\n" + ("\n".join(top_kr) if top_kr else "데이터 없음")
    )
    en = (
        f"📊 Weekly Postmortem Report\nLookback: last {CONFIG.weekly_report_lookback_days} days\nClosed trades: {total}\nTake Profit: {wins} / Stop Loss: {losses}\n"
        f"Win Rate: {win_rate:.1f}%\nAverage PnL%: {avg_pnl_pct:.2f}%\nAverage Hold Time: {avg_hold:.1f} min\n\n"
        f"By Grade: A {grades['A']} / B {grades['B']} / C {grades['C']} / D {grades['D']}\n\nTop 3 Stop-Loss Causes\n" + ("\n".join(top_en) if top_en else "No data")
    )
    return kr, en


def maybe_send_weekly_report() -> None:
    if not CONFIG.telegram_private_enabled or not CONFIG.telegram_private_send_weekly_report:
        return
    local_now = get_local_now()
    if local_now.weekday() != CONFIG.weekly_report_weekday:
        return
    if (local_now.hour, local_now.minute) < (CONFIG.weekly_report_hour, CONFIG.weekly_report_minute):
        return
    wk = weekly_report_key(local_now)
    if get_meta_value("weekly_report_sent_week") == wk:
        return
    built = build_weekly_report()
    if not built:
        return
    kr, en = built
    lang = CONFIG.telegram_private_message_language
    text = kr if lang == "kr" else en if lang == "en" else kr + "\n\n--------------------\n\n" + en
    send_private_telegram(text)
    set_meta_value("weekly_report_sent_week", wk)
    log_event("weekly_report_sent", {"week_key": wk})


def maybe_resolve_closed_trade(binance: BinanceFuturesClient) -> None:
    trade = get_latest_open_trade(CONFIG.symbol)
    if not trade:
        return
    pos = get_position_state(binance.position_risk(CONFIG.symbol), CONFIG.symbol)
    if pos["side"] != "flat" and pos["qty"] > 0:
        return
    exit_price, exit_reason = detect_exit_from_user_trades(binance, trade)
    if exit_price is None or exit_reason is None:
        return
    exit_row = record_exit(trade, exit_price, exit_reason)
    record_postmortem(trade, exit_row)
    maybe_send_stoploss_postmortem(trade, exit_row)


# =========================
# Decision execution
# =========================
def build_decision(oa: OpenAIResponsesClient, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    decision = oa.trade_decision(snapshot)
    return apply_scorecard(snapshot, decision)


def clean_stale_orders_if_flat(binance: BinanceFuturesClient) -> None:
    pos = get_position_state(binance.position_risk(CONFIG.symbol), CONFIG.symbol)
    if pos["side"] == "flat":
        try:
            binance.cancel_all_open_orders(CONFIG.symbol)
        except Exception:
            pass


def run_cycle(binance: BinanceFuturesClient, oa: OpenAIResponsesClient) -> None:
    maybe_resolve_closed_trade(binance)
    maybe_send_weekly_report()
    maybe_send_periodic_notice()

    snapshot = build_snapshot(binance, oa)
    log_event("snapshot", snapshot)

    position = get_position_state(binance.position_risk(CONFIG.symbol), CONFIG.symbol)
    decision = build_decision(oa, snapshot)
    log_event("model_decision", decision)

    if position["side"] != "flat":
        log_event("skip_existing_position", position)
        send_cycle_telegram(decision, snapshot, existing_position=position)
        return

    clean_stale_orders_if_flat(binance)

    if decision.get("action") == "flat" or decision.get("grade") == "D":
        log_event("skip_decision", {"ok": False, "reason": "model_flat"})
        send_cycle_telegram(decision, snapshot)
        return

    if decision.get("grade") == "C":
        log_event("alert_only_decision", {"ok": True, "grade": "C"})
        send_cycle_telegram(decision, snapshot)
        return

    if CONFIG.dry_run:
        log_event("dry_run_order_plan", {
            "action": decision.get("action"),
            "entry": decision.get("entry"),
            "stop_loss": decision.get("stop_loss"),
            "take_profit": decision.get("take_profit"),
            "rr": decision.get("risk_reward"),
            "grade": decision.get("grade"),
        })
        send_cycle_telegram(decision, snapshot)
        return

    execute_trade(binance, decision, snapshot)
    send_cycle_telegram(decision, snapshot)


# =========================
# Sleep helpers
# =========================
def sleep_until_next_quarter_hour() -> None:
    now = now_utc()
    next_minute = ((now.minute // 15) + 1) * 15
    if next_minute >= 60:
        next_run = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    else:
        next_run = now.replace(minute=next_minute, second=0, microsecond=0)
    next_run += timedelta(seconds=CONFIG.schedule_buffer_sec)
    delay = max(0, int((next_run - now).total_seconds()))
    log_event("sleep", {"seconds": delay, "until_utc": next_run.isoformat(), "schedule": "15m_close_aligned", "buffer_sec": CONFIG.schedule_buffer_sec})
    time.sleep(delay)


# =========================
# main
# =========================
def main() -> None:
    init_db()
    if not CONFIG.api_key or not CONFIG.api_secret or not CONFIG.openai_api_key:
        raise RuntimeError("Missing required API keys in .env")

    binance = BinanceFuturesClient(CONFIG.api_key, CONFIG.api_secret, testnet=CONFIG.testnet)
    oa = OpenAIResponsesClient(CONFIG.openai_api_key)

    log_event("startup", {
        "symbol": CONFIG.symbol,
        "dry_run": CONFIG.dry_run,
        "run_mode": CONFIG.run_mode,
        "testnet": CONFIG.testnet,
        "openai_model": CONFIG.openai_model,
        "leverage": CONFIG.leverage,
        "margin_type": CONFIG.margin_type,
        "position_size_fraction": CONFIG.position_size_fraction,
        "news_filter_enabled": CONFIG.news_filter_enabled,
        "telegram_main_enabled": CONFIG.telegram_main_enabled,
        "telegram_private_enabled": CONFIG.telegram_private_enabled,
        "bb_length": CONFIG.bb_length,
        "bb_stddev": CONFIG.bb_stddev,
    })

    if CONFIG.telegram_main_enabled and CONFIG.telegram_main_send_startup:
        send_main_telegram(f"🚀 BTC 봇 시작\n심볼: {CONFIG.symbol}\n실주문: {'ON' if not CONFIG.dry_run else 'OFF'}\n주기: 15분")
    if CONFIG.telegram_private_enabled and CONFIG.telegram_private_send_startup:
        send_private_telegram(f"🚀 BTC bot started\nSymbol: {CONFIG.symbol}\nLive Orders: {'ON' if not CONFIG.dry_run else 'OFF'}\nSchedule: 15m")

    binance.sync_server_time()
    ensure_symbol_trade_settings(binance)

    if CONFIG.run_mode == "once":
        run_cycle(binance, oa)
        return

    first = True
    while True:
        try:
            if first and CONFIG.run_on_start:
                run_cycle(binance, oa)
            else:
                sleep_until_next_quarter_hour()
                binance.sync_server_time()
                run_cycle(binance, oa)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log_event("cycle_error", {"error": str(e)})
            if CONFIG.telegram_main_enabled and CONFIG.telegram_main_send_errors:
                send_main_telegram(f"❌ 봇 오류\n- 단계: loop\n- 오류: {e}")
            if CONFIG.telegram_private_enabled and CONFIG.telegram_private_send_errors:
                send_private_telegram(f"❌ Bot Error\n- Stage: loop\n- Error: {e}")
            time.sleep(15)
        finally:
            first = False


if __name__ == "__main__":
    main()
