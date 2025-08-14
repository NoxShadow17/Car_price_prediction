import json
import os
import sys
from typing import Dict

import joblib
import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QSpinBox,
    QPushButton,
    QMessageBox,
)


ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
DEFAULT_MODEL_PATH = os.path.join(ROOT_DIR, "models", "car_price_model.joblib")
DEFAULT_META_PATH = os.path.join(ROOT_DIR, "models", "metadata.json")


def format_inr(amount: float) -> str:
    try:
        n = int(round(amount))
    except Exception:
        return str(amount)
    s = str(n)
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts + [last3])


class CarPriceApp(QWidget):
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, meta_path: str = DEFAULT_META_PATH):
        super().__init__()
        self.setWindowTitle("Car Price Predictor")
        self.model_path = model_path
        self.meta_path = meta_path
        self.model = None
        self.meta: Dict = {}
        self._load_assets()
        self._build_ui()

    def _load_assets(self):
        if not os.path.exists(self.model_path):
            QMessageBox.critical(self, "Model Missing", f"Model file not found at: {self.model_path}\nPlease run training first.")
            return
        if not os.path.exists(self.meta_path):
            QMessageBox.critical(self, "Metadata Missing", f"Metadata file not found at: {self.meta_path}\nPlease run training first.")
            return
        self.model = joblib.load(self.model_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

    def _build_ui(self):
        layout = QVBoxLayout()

        form = QFormLayout()
        self.company_cb = QComboBox()
        self.fuel_cb = QComboBox()
        self.name_le = QLineEdit()
        self.year_sb = QSpinBox()
        self.kms_sb = QSpinBox()

        # Populate widgets
        companies = self.meta.get("companies", [])
        fuels = self.meta.get("fuel_types", [])
        self.company_cb.addItems(companies)
        self.fuel_cb.addItems(fuels)

        year_min = int(self.meta.get("year_min", 2000))
        year_max = int(self.meta.get("year_max", 2025))
        self.year_sb.setRange(year_min, year_max)
        self.year_sb.setValue(year_max)

        kms_max = int(self.meta.get("kms_max", 500000))
        self.kms_sb.setRange(0, max(1000, kms_max))
        self.kms_sb.setSingleStep(1000)
        self.kms_sb.setValue(min(50000, max(0, kms_max)))

        form.addRow("Company", self.company_cb)
        form.addRow("Fuel Type", self.fuel_cb)
        form.addRow("Model Name", self.name_le)
        form.addRow("Year", self.year_sb)
        form.addRow("Kms Driven", self.kms_sb)

        layout.addLayout(form)

        btns = QHBoxLayout()
        self.predict_btn = QPushButton("Predict Price")
        self.reset_btn = QPushButton("Reset")
        btns.addWidget(self.predict_btn)
        btns.addWidget(self.reset_btn)
        layout.addLayout(btns)

        self.result_lbl = QLabel("Enter details and click Predict Price")
        self.result_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.result_lbl)

        self.setLayout(layout)

        self.predict_btn.clicked.connect(self.on_predict)
        self.reset_btn.clicked.connect(self.on_reset)

    def on_reset(self):
        if self.company_cb.count() > 0:
            self.company_cb.setCurrentIndex(0)
        if self.fuel_cb.count() > 0:
            self.fuel_cb.setCurrentIndex(0)
        self.name_le.clear()
        self.year_sb.setValue(self.year_sb.maximum())
        self.kms_sb.setValue(0)
        self.result_lbl.setText("Enter details and click Predict Price")

    def on_predict(self):
        if self.model is None:
            QMessageBox.warning(self, "Model Not Loaded", "Model is not loaded. Please train first.")
            return

        name = self.name_le.text().strip()
        company = self.company_cb.currentText().strip()
        fuel = self.fuel_cb.currentText().strip()
        year = int(self.year_sb.value())
        kms = int(self.kms_sb.value())

        if not name:
            QMessageBox.information(self, "Missing Model Name", "Please enter a car model name (e.g., Swift, i20, Polo)")
            return

        data = pd.DataFrame([
            {
                "name": name,
                "company": company,
                "year": year,
                "kms_driven": kms,
                "fuel_type": fuel,
            }
        ])

        try:
            pred = float(self.model.predict(data)[0])
        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", f"Failed to predict: {e}")
            return

        inr = format_inr(pred)
        self.result_lbl.setText(f"Estimated Price: ₹ {inr}")


def main():
    app = QApplication(sys.argv)
    win = CarPriceApp()
    win.resize(480, 260)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
