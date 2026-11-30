# Web Demo — Dự đoán Khách hàng Đăng ký Bank Marketing (Nhóm 09)

Ứng dụng web Flask độc lập hỗ trợ nhân viên sale nhập thông tin khách hàng, dự đoán khả năng đăng ký mở thẻ tín dụng có kỳ hạn và sắp xếp danh sách ưu tiên liên hệ theo điểm xác suất dự đoán.

## Cấu trúc thư mục

```text
webDemo/
├── app.py                  # Flask backend (GET /, POST /predict)
├── model_service.py        # Load artifacts & dự đoán độc lập với Flask
├── database.py             # SQLite riêng tại instance/webdemo.db
├── requirements.txt
├── models/
│   ├── cleaning_params.joblib
│   ├── preprocessor.joblib
│   ├── selected_features.joblib
│   ├── best_model.joblib
│   └── model_config.json
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/main.js
```

## Cài đặt & Chạy ứng dụng

```bash
cd /d D:\datamining\webDemo
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Sau đó mở trình duyệt tại `http://127.0.0.1:5000/`.

