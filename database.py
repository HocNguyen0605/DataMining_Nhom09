"""
database.py — Quản lý SQLite cho dự án dự đoán mở thẻ tín dụng có kỳ hạn
Nhóm 09 — Tuần 10: Database (quy mô nhỏ)

Cấu trúc 3 bảng:
  - customers   : lưu thông tin khách hàng được nhập vào web
  - predictions : lưu kết quả dự đoán (FK → customers)
  - model_logs  : lưu metadata về model đang dùng (tên, phiên bản, tham số)
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── Đường dẫn file database ──────────────────────────────────────────────────
DB_PATH = Path(__file__).parent / "datamining_nhom09.db"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Khởi tạo / kết nối
# ─────────────────────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    """Trả về connection tới SQLite (tạo file nếu chưa có)."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row          # truy cập cột bằng tên
    conn.execute("PRAGMA foreign_keys = ON") # bật ràng buộc FK
    return conn


def init_db() -> None:
    """
    Tạo toàn bộ schema lần đầu (idempotent — gọi nhiều lần không lỗi).
    Gọi hàm này 1 lần khi khởi động web app.
    """
    conn = get_connection()
    cur = conn.cursor()

    # ── Bảng 1: customers ──────────────────────────────────────────────────
    # Lưu thông tin đầu vào do user nhập trên giao diện web
    cur.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime')),

            -- Thông tin nhân khẩu
            age         INTEGER,
            job         TEXT,
            marital     TEXT,
            education   TEXT,

            -- Thông tin tài chính
            default_    TEXT,           -- tên cột 'default' là từ khoá Python nên dùng default_
            balance     REAL,
            housing     TEXT,
            loan        TEXT,

            -- Thông tin liên hệ
            contact     TEXT,
            day         INTEGER,
            month       TEXT,
            duration    INTEGER,

            -- Thông tin chiến dịch
            campaign    INTEGER,
            pdays       INTEGER,
            previous    INTEGER,
            poutcome    TEXT
        )
    """)

    # ── Bảng 2: predictions ───────────────────────────────────────────────
    # Lưu kết quả dự đoán, FK trỏ về customers
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id     INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            predicted_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime')),

            -- Kết quả dự đoán
            model_name      TEXT,           -- 'gradient_boosting', 'deepinsight', ...
            prediction      TEXT NOT NULL,  -- 'yes' hoặc 'no'
            probability_yes REAL,           -- xác suất khách hàng mở thẻ (0–1)

            -- Metadata
            threshold       REAL DEFAULT 0.5,
            notes           TEXT            -- ghi chú tự do (JSON hoặc plain text)
        )
    """)

    # ── Bảng 3: model_logs ────────────────────────────────────────────────
    # Lưu thông tin các model đã được train / deploy
    cur.execute("""
        CREATE TABLE IF NOT EXISTS model_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime')),
            model_name  TEXT    NOT NULL,
            version     TEXT,
            params      TEXT,           -- JSON string của hyperparameter
            roc_auc     REAL,
            pr_auc      REAL,
            f1_score    REAL,
            notes       TEXT
        )
    """)

    conn.commit()
    conn.close()
    print(f"[DB] Database khởi tạo tại: {DB_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CRUD — customers
# ─────────────────────────────────────────────────────────────────────────────

def insert_customer(data: dict) -> int:
    """
    Thêm một khách hàng mới.

    Parameters
    ----------
    data : dict
        Các key tương ứng với cột trong bảng customers.
        Ví dụ: {'age': 35, 'job': 'technician', ...}

    Returns
    -------
    int
        ID của bản ghi vừa tạo.
    """
    cols = [
        "age", "job", "marital", "education",
        "default_", "balance", "housing", "loan",
        "contact", "day", "month", "duration",
        "campaign", "pdays", "previous", "poutcome",
    ]
    values = [data.get(c) for c in cols]
    placeholders = ", ".join(["?"] * len(cols))
    col_names = ", ".join(cols)

    conn = get_connection()
    cur = conn.execute(
        f"INSERT INTO customers ({col_names}) VALUES ({placeholders})",
        values,
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_customer(customer_id: int) -> Optional[dict]:
    """Lấy 1 khách hàng theo ID. Trả về dict hoặc None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM customers WHERE id = ?", (customer_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_customers(limit: int = 100, offset: int = 0) -> list[dict]:
    """Lấy danh sách khách hàng (phân trang)."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM customers ORDER BY id DESC LIMIT ? OFFSET ?",
        (limit, offset),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# 3. CRUD — predictions
# ─────────────────────────────────────────────────────────────────────────────

def insert_prediction(
    customer_id: int,
    prediction: str,
    probability_yes: float,
    model_name: str = "gradient_boosting",
    threshold: float = 0.5,
    notes: Optional[str] = None,
) -> int:
    """
    Lưu kết quả dự đoán cho một khách hàng.

    Parameters
    ----------
    customer_id     : ID khách hàng (phải tồn tại trong bảng customers)
    prediction      : 'yes' hoặc 'no'
    probability_yes : xác suất mô hình dự đoán là 'yes' (0.0 – 1.0)
    model_name      : tên model sử dụng
    threshold       : ngưỡng quyết định
    notes           : ghi chú tuỳ ý

    Returns
    -------
    int : ID bản ghi prediction vừa tạo
    """
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO predictions
           (customer_id, model_name, prediction, probability_yes, threshold, notes)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (customer_id, model_name, prediction, probability_yes, threshold, notes),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_predictions_by_customer(customer_id: int) -> list[dict]:
    """Lấy tất cả lượt dự đoán của 1 khách hàng."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM predictions WHERE customer_id = ? ORDER BY predicted_at DESC",
        (customer_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_recent_predictions(limit: int = 50) -> list[dict]:
    """
    Lấy lịch sử dự đoán gần nhất (JOIN với customers để có đủ thông tin).
    Dùng cho trang lịch sử trên web.
    """
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT
            p.id            AS pred_id,
            p.predicted_at,
            p.model_name,
            p.prediction,
            p.probability_yes,
            p.threshold,
            c.id            AS customer_id,
            c.age,
            c.job,
            c.marital,
            c.education,
            c.balance,
            c.duration,
            c.campaign
        FROM predictions p
        JOIN customers c ON p.customer_id = c.id
        ORDER BY p.predicted_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_stats() -> dict:
    """
    Trả về thống kê tổng quan cho dashboard:
      - Tổng số lượt dự đoán
      - Số lượt dự đoán 'yes' / 'no'
      - Tỷ lệ 'yes'
    """
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    yes   = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE prediction = 'yes'"
    ).fetchone()[0]
    no    = total - yes
    conn.close()
    return {
        "total": total,
        "yes": yes,
        "no": no,
        "rate_yes": round(yes / total, 4) if total > 0 else 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. CRUD — model_logs
# ─────────────────────────────────────────────────────────────────────────────

def log_model(
    model_name: str,
    version: str = "1.0",
    params: Optional[dict] = None,
    roc_auc: Optional[float] = None,
    pr_auc: Optional[float] = None,
    f1_score: Optional[float] = None,
    notes: Optional[str] = None,
) -> int:
    """Ghi thông tin 1 model vào bảng model_logs."""
    params_json = json.dumps(params, ensure_ascii=False) if params else None
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO model_logs
           (model_name, version, params, roc_auc, pr_auc, f1_score, notes)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (model_name, version, params_json, roc_auc, pr_auc, f1_score, notes),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_model_logs() -> list[dict]:
    """Lấy toàn bộ lịch sử model đã log."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM model_logs ORDER BY logged_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# 5. Hàm tiện ích tổng hợp — dùng trong web app
# ─────────────────────────────────────────────────────────────────────────────

def save_prediction_full(
    customer_data: dict,
    prediction: str,
    probability_yes: float,
    model_name: str = "gradient_boosting",
    threshold: float = 0.5,
) -> dict:
    """
    Lưu đầy đủ 1 lượt dự đoán: tạo customer rồi lưu prediction.

    Parameters
    ----------
    customer_data   : dict thông tin khách hàng (các key như trong bảng customers)
    prediction      : 'yes' / 'no'
    probability_yes : xác suất mô hình (float 0–1)
    model_name      : tên model
    threshold       : ngưỡng quyết định

    Returns
    -------
    dict với customer_id và prediction_id
    """
    cid = insert_customer(customer_data)
    pid = insert_prediction(
        customer_id=cid,
        prediction=prediction,
        probability_yes=probability_yes,
        model_name=model_name,
        threshold=threshold,
    )
    return {"customer_id": cid, "prediction_id": pid}


# ─────────────────────────────────────────────────────────────────────────────
# 6. Chạy trực tiếp để test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # -- Bước 1: khởi tạo database
    init_db()

    # -- Bước 2: log model Gradient Boosting
    log_model(
        model_name="gradient_boosting",
        version="run2_finetune",
        params={"n_estimators": 50, "learning_rate": 0.1, "max_depth": 5},
        roc_auc=0.921,
        pr_auc=0.701,
        f1_score=0.635,
        notes="Mô hình tốt nhất sau fine-tune",
    )
    print("[DB] Đã log model Gradient Boosting")

    # -- Bước 3: giả lập 3 lượt dự đoán mẫu
    samples = [
        {
            "data": {
                "age": 35, "job": "technician", "marital": "married",
                "education": "secondary", "default_": "no", "balance": 1500,
                "housing": "yes", "loan": "no", "contact": "cellular",
                "day": 15, "month": "may", "duration": 320,
                "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown",
            },
            "prediction": "yes",
            "prob": 0.72,
        },
        {
            "data": {
                "age": 58, "job": "management", "marital": "married",
                "education": "tertiary", "default_": "no", "balance": 2143,
                "housing": "yes", "loan": "no", "contact": "unknown",
                "day": 5, "month": "may", "duration": 261,
                "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown",
            },
            "prediction": "no",
            "prob": 0.18,
        },
        {
            "data": {
                "age": 44, "job": "blue-collar", "marital": "single",
                "education": "secondary", "default_": "no", "balance": 29,
                "housing": "yes", "loan": "no", "contact": "unknown",
                "day": 5, "month": "may", "duration": 151,
                "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown",
            },
            "prediction": "no",
            "prob": 0.09,
        },
    ]

    for s in samples:
        result = save_prediction_full(
            customer_data=s["data"],
            prediction=s["prediction"],
            probability_yes=s["prob"],
            model_name="gradient_boosting",
        )
        print(f"  Lưu: customer_id={result['customer_id']}, "
              f"prediction_id={result['prediction_id']}, "
              f"result={s['prediction']} (prob={s['prob']})")

    # -- Bước 4: kiểm tra lịch sử
    print("\n--- Lịch sử dự đoán gần nhất ---")
    for row in get_recent_predictions(10):
        print(f"  [{row['pred_id']}] age={row['age']}, job={row['job']}, "
              f"result={row['prediction']}, prob={row['probability_yes']:.2f}, "
              f"at={row['predicted_at']}")

    # -- Bước 5: thống kê
    stats = get_stats()
    print(f"\n--- Thống kê ---")
    print(f"  Tổng lượt dự đoán : {stats['total']}")
    print(f"  Mở thẻ (yes)      : {stats['yes']}")
    print(f"  Không mở (no)     : {stats['no']}")
    print(f"  Tỷ lệ yes         : {stats['rate_yes']:.1%}")
    print(f"\n[DB] File database: {DB_PATH}")
