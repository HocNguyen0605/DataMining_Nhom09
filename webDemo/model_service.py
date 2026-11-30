"""
model_service.py — Module tải artifact và dự đoán độc lập cho Web Demo Bank Marketing.
Không import notebook, không đọc trực tiếp dataset bank-full.csv.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Thư mục artifact độc lập trong webDemo/models
MODELS_DIR = Path(__file__).resolve().parent / "models"

NUMERIC_COLS = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
IQR_COLS = ["age", "balance", "campaign", "pdays", "previous"]

CATEGORICAL_OPTIONS = {
    "job": [
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown",
    ],
    "marital": ["married", "single", "divorced"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["yes", "no"],
    "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "poutcome": ["unknown", "failure", "other", "success"],
}

# Tải artifact một lần khi khởi động module
_ARTIFACTS: dict[str, Any] | None = None


def load_artifacts() -> dict[str, Any]:
    """Tải toàn bộ artifact từ webDemo/models/ một lần và cache trong bộ nhớ."""
    global _ARTIFACTS
    if _ARTIFACTS is not None:
        return _ARTIFACTS

    required_files = [
        "cleaning_params.joblib",
        "preprocessor.joblib",
        "selected_features.joblib",
        "best_model.joblib",
        "model_config.json",
    ]
    missing_files = [f for f in required_files if not (MODELS_DIR / f).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Thiếu artifact trong {MODELS_DIR}: {missing_files}. "
            "Hãy export và copy đầy đủ artifact từ project mô hình sang webDemo/models/."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cleaning_params = joblib.load(MODELS_DIR / "cleaning_params.joblib")
        preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
        selected_features = list(joblib.load(MODELS_DIR / "selected_features.joblib"))
        model = joblib.load(MODELS_DIR / "best_model.joblib")

    config = json.loads((MODELS_DIR / "model_config.json").read_text(encoding="utf-8"))
    expected_raw_cols = (
        list(preprocessor.feature_names_in_)
        if hasattr(preprocessor, "feature_names_in_")
        else config.get("expected_raw_features", [])
    )

    _ARTIFACTS = {
        "cleaning_params": cleaning_params,
        "preprocessor": preprocessor,
        "selected_features": selected_features,
        "model": model,
        "config": config,
        "expected_raw_cols": expected_raw_cols,
    }
    return _ARTIFACTS


def get_model_info() -> dict[str, Any]:
    """Trả về metadata cấu hình của model đang phục vụ."""
    artifacts = load_artifacts()
    cfg = artifacts["config"]
    return {
        "model_name": cfg.get("model_name", "gradient_boosting"),
        "version": cfg.get("version", "run2_finetune"),
        "threshold": float(cfg.get("threshold", 0.5)),
        "use_duration": "duration" in artifacts["expected_raw_cols"],
        "selected_features_count": len(artifacts["selected_features"]),
        "test_metrics": cfg.get("test_metrics", {}),
    }


def _validate_and_normalize_input(raw_data: dict[str, Any], use_duration: bool) -> dict[str, Any]:
    """Kiểm tra kiểu dữ liệu và chuẩn hóa input từ form trước khi đưa vào cleaning."""
    cleaned: dict[str, Any] = {}

    int_rules = {
        "age": (18, 120, "Tuổi (age)"),
        "day": (1, 31, "Ngày liên hệ trong tháng (day)"),
        "campaign": (1, 100, "Số lần liên hệ chiến dịch này (campaign)"),
        "pdays": (-1, 1000, "Số ngày từ lần liên hệ trước (pdays)"),
        "previous": (0, 500, "Số lần liên hệ trước đây (previous)"),
    }
    for col, (min_v, max_v, label) in int_rules.items():
        val = raw_data.get(col)
        if val is None or str(val).strip() == "":
            raise ValueError(f"Vui lòng nhập {label}.")
        try:
            num = float(str(val).strip())
        except ValueError as exc:
            raise ValueError(f"{label} phải là số nguyên hợp lệ.") from exc
        if not np.isfinite(num) or num % 1 != 0:
            raise ValueError(f"{label} phải là số nguyên.")
        iv = int(num)
        if iv < min_v or iv > max_v:
            raise ValueError(f"{label} phải nằm trong khoảng [{min_v}, {max_v}].")
        cleaned[col] = iv

    # Balance cho phép số âm hợp lệ
    bal_raw = raw_data.get("balance")
    if bal_raw is None or str(bal_raw).strip() == "":
        raise ValueError("Vui lòng nhập Số dư tài khoản (balance).")
    try:
        bal = float(str(bal_raw).strip())
    except ValueError as exc:
        raise ValueError("Số dư tài khoản (balance) phải là số hợp lệ.") from exc
    if not np.isfinite(bal):
        raise ValueError("Số dư tài khoản (balance) không hợp lệ.")
    cleaned["balance"] = bal

    # Duration: bắt buộc >= 0 nếu model có dùng, hoặc optional nếu không dùng
    dur_raw = raw_data.get("duration")
    if dur_raw is None or str(dur_raw).strip() == "":
        cleaned["duration"] = 0 if use_duration else None
    else:
        try:
            dur = float(str(dur_raw).strip())
        except ValueError as exc:
            raise ValueError("Thời lượng cuộc gọi (duration) phải là số nguyên >= 0.") from exc
        if not np.isfinite(dur) or dur < 0 or dur % 1 != 0:
            raise ValueError("Thời lượng cuộc gọi (duration) phải là số nguyên >= 0.")
        cleaned["duration"] = int(dur)

    # Categorical columns
    for col, allowed in CATEGORICAL_OPTIONS.items():
        val = raw_data.get(col)
        if val is None or str(val).strip() == "":
            cleaned[col] = "unknown" if "unknown" in allowed else allowed[0]
        else:
            norm = str(val).strip().lower()
            # Cho phép unknown hoặc giá trị hợp lệ (OneHotEncoder có handle_unknown='ignore')
            cleaned[col] = norm

    return cleaned


def clean_customer_features(df_input: pd.DataFrame, cleaning_params: dict[str, Any]) -> pd.DataFrame:
    """
    Kế thừa logic cleaning của notebook nhưng không yêu cầu cột target y.
    Sử dụng median và ngưỡng IQR đã học từ tập train (không fit lại).
    """
    cleaned = df_input.copy(deep=True)
    cleaned.columns = cleaned.columns.str.strip()

    for col in cleaned.columns:
        if col in NUMERIC_COLS:
            values = pd.to_numeric(cleaned[col], errors="coerce")
            invalid = values.notna() & ~np.isfinite(values)
            if col == "age":
                invalid = invalid | (values <= 0)
            elif col == "campaign":
                invalid = invalid | (values < 1)
            elif col in ["duration", "previous"]:
                invalid = invalid | (values < 0)
            elif col == "pdays":
                invalid = invalid | (values < -1)
            elif col == "day":
                invalid = invalid | (values < 1) | (values > 31)
            values = values.mask(invalid)

            fill_value = cleaning_params.get("medians", {}).get(col)
            if values.isna().any() and fill_value is not None:
                values = values.fillna(fill_value)
            cleaned[col] = values
        else:
            cleaned[col] = (
                cleaned[col]
                .astype("string")
                .str.strip()
                .str.lower()
                .replace("", pd.NA)
                .fillna("unknown")
            )

    # Áp dụng IQR capping theo ngưỡng đã lưu; riêng pdays giữ nguyên -1
    bounds = cleaning_params.get("bounds", {})
    for col in IQR_COLS:
        if col not in cleaned.columns:
            continue
        bound = bounds.get(col)
        if bound is None:
            continue
        mask = cleaned[col].notna()
        if col == "pdays":
            mask = mask & cleaned[col].ne(-1)
        cleaned.loc[mask, col] = cleaned.loc[mask, col].clip(bound["lower"], bound["upper"])

    return cleaned


def _classify_priority(probability_yes: float, threshold: float) -> tuple[str, str, str]:
    """Phân tầng mức độ ưu tiên liên hệ cho nhân viên sale dựa trên điểm dự đoán."""
    if probability_yes >= 0.70:
        return (
            "high",
            "Ưu tiên CAO — Liên hệ ngay",
            "Khách hàng có tín hiệu đăng ký rất tích cực. Sale nên ưu tiên gọi tư vấn trong đợt đầu.",
        )
    if probability_yes >= threshold:
        return (
            "medium",
            "Ưu tiên TRUNG BÌNH — Nên liên hệ",
            "Khách hàng vượt ngưỡng dự đoán đăng ký. Nên xếp lịch gọi sau nhóm ưu tiên cao.",
        )
    return (
        "low",
        "Ưu tiên THẤP — Theo dõi sau",
        "Điểm dự đoán thấp hơn ngưỡng. Có thể chăm sóc tự động hoặc liên hệ sau cùng.",
    )


def predict_customer(data: dict[str, Any]) -> dict[str, Any]:
    """
    Nhận dictionary thông tin 1 khách hàng, chạy cleaning -> preprocessor -> feature align -> model,
    trả về nhãn dự đoán, điểm dự đoán (probability_yes) và mức độ ưu tiên liên hệ.
    """
    artifacts = load_artifacts()
    expected_cols = artifacts["expected_raw_cols"]
    use_duration = "duration" in expected_cols

    normalized = _validate_and_normalize_input(data, use_duration=use_duration)

    # Tạo DataFrame 1 dòng đúng schema cột đầu vào của preprocessor
    row_dict = {col: normalized.get(col) for col in expected_cols}
    df_row = pd.DataFrame([row_dict], columns=expected_cols)

    # Cleaning không fit lại
    df_clean = clean_customer_features(df_row, artifacts["cleaning_params"])

    # Preprocessing (OneHotEncoder + StandardScaler)
    preprocessor = artifacts["preprocessor"]
    X_transformed = preprocessor.transform(df_clean)
    if not isinstance(X_transformed, pd.DataFrame):
        feat_names = (
            list(preprocessor.get_feature_names_out())
            if hasattr(preprocessor, "get_feature_names_out")
            else artifacts["selected_features"]
        )
        X_transformed = pd.DataFrame(X_transformed, columns=feat_names)

    # Căn chỉnh đúng danh sách và thứ tự feature của checkpoint
    selected_features = artifacts["selected_features"]
    for col in selected_features:
        if col not in X_transformed.columns:
            X_transformed[col] = 0.0
    X_final = X_transformed[selected_features]

    model = artifacts["model"]
    proba = model.predict_proba(X_final)[0]

    # Không giả định cứng vị trí class Yes — tra cứu theo model.classes_
    classes = list(model.classes_)
    pos_class = artifacts["config"].get("positive_class", 1)
    if pos_class in classes:
        yes_idx = classes.index(pos_class)
    elif "yes" in classes:
        yes_idx = classes.index("yes")
    else:
        yes_idx = 1 if len(classes) > 1 else 0

    probability_yes = float(proba[yes_idx])
    threshold = float(artifacts["config"].get("threshold", 0.5))
    prediction = "yes" if probability_yes >= threshold else "no"
    priority_level, priority_label, priority_advice = _classify_priority(probability_yes, threshold)

    return {
        "prediction": prediction,
        "probability_yes": round(probability_yes, 6),
        "score_percent": round(probability_yes * 100, 2),
        "threshold": threshold,
        "model_name": artifacts["config"].get("model_name", "gradient_boosting"),
        "model_version": artifacts["config"].get("version", "run2_finetune"),
        "priority_level": priority_level,
        "priority_label": priority_label,
        "priority_advice": priority_advice,
        "normalized_input": normalized,
    }

