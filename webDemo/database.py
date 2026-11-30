"""
database.py — SQLite riêng cho ứng dụng Web Demo tại webDemo/instance/webdemo.db.
Độc lập hoàn toàn với database trong thư mục huấn luyện DataMining_Nhom09.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Optional

INSTANCE_DIR = Path(__file__).resolve().parent / "instance"
DB_PATH = INSTANCE_DIR / "webdemo.db"


def get_connection() -> sqlite3.Connection:
    """Trả về kết nối tới SQLite (tự tạo thư mục instance/ nếu chưa có)."""
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    """Khởi tạo schema SQLite (idempotent — gọi nhiều lần không lỗi)."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime')),

            age         INTEGER,
            job         TEXT,
            marital     TEXT,
            education   TEXT,

            default_    TEXT,
            balance     REAL,
            housing     TEXT,
            loan        TEXT,

            contact     TEXT,
            day         INTEGER,
            month       TEXT,
            duration    INTEGER,

            campaign    INTEGER,
            pdays       INTEGER,
            previous    INTEGER,
            poutcome    TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id     INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            predicted_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime')),

            model_name      TEXT,
            prediction      TEXT    NOT NULL,
            probability_yes REAL    NOT NULL,
            threshold       REAL    DEFAULT 0.5,
            priority_level  TEXT    DEFAULT 'low',
            notes           TEXT
        )
    """)

    conn.commit()
    conn.close()


def insert_customer(data: dict[str, Any]) -> int:
    """Lưu thông tin khách hàng (map 'default' -> cột 'default_', duration nullable)."""
    mapped = dict(data)
    if "default" in mapped and "default_" not in mapped:
        mapped["default_"] = mapped["default"]

    cols = [
        "age", "job", "marital", "education",
        "default_", "balance", "housing", "loan",
        "contact", "day", "month", "duration",
        "campaign", "pdays", "previous", "poutcome",
    ]
    values = [mapped.get(c) for c in cols]
    placeholders = ", ".join(["?"] * len(cols))
    col_names = ", ".join(cols)

    conn = get_connection()
    cur = conn.execute(
        f"INSERT INTO customers ({col_names}) VALUES ({placeholders})",
        values,
    )
    conn.commit()
    new_id = int(cur.lastrowid)
    conn.close()
    return new_id


def insert_prediction(
    customer_id: int,
    prediction: str,
    probability_yes: float,
    model_name: str = "gradient_boosting",
    threshold: float = 0.5,
    priority_level: str = "low",
    notes: Optional[str] = None,
) -> int:
    """Lưu kết quả dự đoán gắn với customer_id."""
    conn = get_connection()
    cur = conn.execute(
        """
        INSERT INTO predictions
            (customer_id, model_name, prediction, probability_yes, threshold, priority_level, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (customer_id, model_name, prediction, probability_yes, threshold, priority_level, notes),
    )
    conn.commit()
    new_id = int(cur.lastrowid)
    conn.close()
    return new_id


def save_prediction_full(
    customer_data: dict[str, Any],
    prediction: str,
    probability_yes: float,
    model_name: str = "gradient_boosting",
    threshold: float = 0.5,
    priority_level: str = "low",
    notes: Optional[str] = None,
) -> dict[str, int]:
    """Lưu trọn vẹn 1 lượt dự đoán: tạo customer trước rồi lưu prediction."""
    cid = insert_customer(customer_data)
    pid = insert_prediction(
        customer_id=cid,
        prediction=prediction,
        probability_yes=probability_yes,
        model_name=model_name,
        threshold=threshold,
        priority_level=priority_level,
        notes=notes,
    )
    return {"customer_id": cid, "prediction_id": pid}


def get_priority_predictions(
    limit: int = 50,
    sort_by: str = "probability",
    filter_pred: str = "all",
) -> list[dict[str, Any]]:
    """
    Lấy danh sách khách hàng đã dự đoán để nhân viên sale ưu tiên liên hệ.
    sort_by = 'probability' (cao -> thấp) hoặc 'recent' (mới nhất -> cũ).
    """
    where_clause = ""
    params: list[Any] = []
    if filter_pred in ("yes", "no"):
        where_clause = "WHERE p.prediction = ?"
        params.append(filter_pred)

    order_clause = (
        "ORDER BY p.probability_yes DESC, p.id DESC"
        if sort_by == "probability"
        else "ORDER BY p.id DESC"
    )
    params.append(limit)

    conn = get_connection()
    rows = conn.execute(
        f"""
        SELECT
            p.id AS pred_id,
            p.predicted_at,
            p.model_name,
            p.prediction,
            p.probability_yes,
            p.threshold,
            p.priority_level,
            c.id AS customer_id,
            c.age,
            c.job,
            c.marital,
            c.education,
            c.default_ AS default_status,
            c.balance,
            c.housing,
            c.loan,
            c.contact,
            c.day,
            c.month,
            c.duration,
            c.campaign,
            c.pdays,
            c.previous,
            c.poutcome
        FROM predictions p
        JOIN customers c ON p.customer_id = c.id
        {where_clause}
        {order_clause}
        LIMIT ?
        """,
        params,
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_stats() -> dict[str, Any]:
    """Thống kê nhanh trên giao diện demo cho nhân viên sale."""
    conn = get_connection()
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN prediction = 'yes' THEN 1 ELSE 0 END) AS yes_count,
            SUM(CASE WHEN probability_yes >= 0.70 THEN 1 ELSE 0 END) AS high_priority
        FROM predictions
        """
    ).fetchone()
    conn.close()
    total = int(row["total"] or 0)
    yes_count = int(row["yes_count"] or 0)
    high_priority = int(row["high_priority"] or 0)
    return {
        "total": total,
        "yes_count": yes_count,
        "no_count": total - yes_count,
        "high_priority": high_priority,
    }

