"""
app.py — Flask Backend cho Web Demo Dự đoán Khách hàng Bank Marketing.
Chạy độc lập hoàn toàn từ thư mục webDemo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, render_template, request

import database
import model_service

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

DEFAULT_FORM: dict[str, Any] = {
    "age": 35,
    "job": "technician",
    "marital": "married",
    "education": "secondary",
    "default": "no",
    "balance": 1500,
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "day": 15,
    "month": "may",
    "duration": 250,
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}


def _bootstrap() -> None:
    """Khởi tạo database và nạp trước artifact khi ứng dụng khởi động."""
    database.init_db()
    model_service.load_artifacts()


_bootstrap()


def _render_page(
    form_data: dict[str, Any],
    result: dict[str, Any] | None = None,
    error_message: str | None = None,
    sort_by: str = "probability",
    filter_pred: str = "all",
    status_code: int = 200,
):
    model_info = model_service.get_model_info()
    priority_list = database.get_priority_predictions(
        limit=50,
        sort_by=sort_by,
        filter_pred=filter_pred,
    )
    stats = database.get_stats()
    return (
        render_template(
            "index.html",
            form_data=form_data,
            categories=model_service.CATEGORICAL_OPTIONS,
            model_info=model_info,
            result=result,
            error_message=error_message,
            priority_list=priority_list,
            stats=stats,
            sort_by=sort_by,
            filter_pred=filter_pred,
        ),
        status_code,
    )


@app.get("/")
def index():
    """Khởi tạo database nếu cần và hiển thị form nhập liệu + danh sách ưu tiên."""
    database.init_db()
    sort_by = request.args.get("sort", "probability")
    filter_pred = request.args.get("filter", "all")
    return _render_page(
        form_data=dict(DEFAULT_FORM),
        sort_by=sort_by,
        filter_pred=filter_pred,
    )


@app.post("/predict")
def predict():
    """Nhận form, kiểm tra dữ liệu, dự đoán qua model_service, lưu SQLite và render kết quả."""
    form_data = {k: request.form.get(k, "") for k in DEFAULT_FORM}
    sort_by = request.form.get("sort", "probability")
    filter_pred = request.form.get("filter", "all")

    try:
        pred_result = model_service.predict_customer(form_data)
    except ValueError as exc:
        return _render_page(
            form_data=form_data,
            error_message=str(exc),
            sort_by=sort_by,
            filter_pred=filter_pred,
            status_code=400,
        )
    except Exception:
        return _render_page(
            form_data=form_data,
            error_message="Không thể thực hiện dự đoán lúc này. Vui lòng kiểm tra lại dữ liệu đầu vào.",
            sort_by=sort_by,
            filter_pred=filter_pred,
            status_code=500,
        )

    # Chỉ lưu vào SQLite sau khi dự đoán thành công
    saved = database.save_prediction_full(
        customer_data=pred_result["normalized_input"],
        prediction=pred_result["prediction"],
        probability_yes=pred_result["probability_yes"],
        model_name=pred_result["model_name"],
        threshold=pred_result["threshold"],
        priority_level=pred_result["priority_level"],
    )
    pred_result["customer_id"] = saved["customer_id"]
    pred_result["prediction_id"] = saved["prediction_id"]

    return _render_page(
        form_data=form_data,
        result=pred_result,
        sort_by=sort_by,
        filter_pred=filter_pred,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

