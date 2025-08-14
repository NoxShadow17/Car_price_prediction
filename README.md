Car Price Prediction System (PyQt5 + scikit-learn)

Requirements
- Python 3.9+ recommended
- Windows/macOS/Linux

Setup
1) Create venv (optional)
   - Windows PowerShell:
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1

2) Install dependencies
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt

Train the model
python src/train_model.py --csv quikr_car.csv

This will create files under `models/`:
- `car_price_model.joblib`
- `metadata.json`

Run the app
python src/app.py

Notes
- The training script performs basic cleaning: removes "Ask For Price", parses Indian-style numbers, filters outliers, and encodes categorical features.
- The GUI uses the saved metadata to populate dropdowns and the saved pipeline to predict.
- If you update the dataset, re-run training.
