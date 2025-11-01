# Startup Profit Prediction Web Application

This Flask application predicts startup profits based on R&D spending, administration costs, marketing spending, and the state of operation using a machine learning model.

## Setup

1. Create a virtual environment:
```bash
python -m venv .venv
```

2. Activate the virtual environment:
- Windows:
```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install requirements:
```bash
pip install -r requirements.txt
```

## Running the Application

1. Make sure you're in the virtual environment
2. Run the Flask application:
```bash
python app.py
```
3. Open a web browser and navigate to: http://127.0.0.1:5000

## Features

- Modern, responsive UI with animated background
- Input validation and error handling
- Support for both form submissions and JSON API
- Automatic package installation
- Debug mode for development
- Template auto-discovery
- Comprehensive logging
- Health check endpoint

## API Usage

The application provides a REST API endpoint at `/predict`:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "rd_spend": 160000,
    "administration": 130000,
    "marketing_spend": 300000,
    "state": "California"
  }'
```

## Project Structure

```
startup_profit_prediction_flask/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── README.md              # Documentation
├── static/                # Static files
└── templates/             # HTML templates
    └── index.html         # Main page template
```