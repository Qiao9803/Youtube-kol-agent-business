"""SQLite 数据库模块 — KOL 结果存储与查询"""

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "kol_results.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """初始化数据库表（幂等）。"""
    conn = _connect()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS kols (
            channel_id              TEXT PRIMARY KEY,
            channel_name            TEXT,
            channel_url             TEXT,
            country                 TEXT,
            language                TEXT,
            subscriber_count        INTEGER,
            video_count_6m          INTEGER,
            median_views            INTEGER,
            median_engagement_rate  REAL,
            category                TEXT,
            confidence              TEXT,
            reasoning               TEXT,
            recent_titles           TEXT,
            thumbnail_url           TEXT,
            discovered_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


def save_kol(kol: dict) -> None:
    """保存或更新一条 KOL 记录。"""
    conn = _connect()
    conn.execute(
        """
        INSERT OR REPLACE INTO kols
            (channel_id, channel_name, channel_url, country, language,
             subscriber_count, video_count_6m, median_views, median_engagement_rate,
             category, confidence, reasoning, recent_titles, thumbnail_url)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            kol["channel_id"],
            kol["channel_name"],
            kol["channel_url"],
            kol.get("country", ""),
            kol.get("language", ""),
            kol.get("subscriber_count", 0),
            kol.get("video_count_6m", 0),
            kol.get("median_views", 0),
            kol.get("median_engagement_rate", 0),
            kol.get("category", ""),
            kol.get("confidence", ""),
            kol.get("reasoning", ""),
            kol.get("recent_titles", ""),
            kol.get("thumbnail_url", ""),
        ),
    )
    conn.commit()
    conn.close()


def get_all_kols() -> list[dict]:
    """获取全部 KOL，按播放量中位数降序。"""
    conn = _connect()
    cursor = conn.execute("SELECT * FROM kols ORDER BY median_views DESC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def kol_exists(channel_id: str) -> bool:
    """检查频道是否已入库。"""
    conn = _connect()
    cursor = conn.execute(
        "SELECT 1 FROM kols WHERE channel_id = ?", (channel_id,)
    )
    exists = cursor.fetchone() is not None
    conn.close()
    return exists


def delete_kol(channel_id: str) -> None:
    """删除一条 KOL 记录。"""
    conn = _connect()
    conn.execute("DELETE FROM kols WHERE channel_id = ?", (channel_id,))
    conn.commit()
    conn.close()


def clear_all() -> None:
    """清空全部 KOL 数据。"""
    conn = _connect()
    conn.execute("DELETE FROM kols")
    conn.commit()
    conn.close()
