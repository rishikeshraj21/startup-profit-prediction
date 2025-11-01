import os
import json
import logging
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, abort

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, 'models', 'startup_profit_model.pkl')
META_PATH = os.path.join(APP_DIR, 'models', 'startup_profit_model_meta.json')

# Configure logging with more detail
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load model (non-fatal). If model file is missing or fails to load the app
# should still start so the developer can view templates and debug.
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)  # Pipeline(preprocess + model)
        logger.info("Model loaded from %s", MODEL_PATH)
    except Exception as e:
        logger.exception("Failed to load model at %s", MODEL_PATH)
        model = None
else:
    logger.warning("Model file not found at %s; predictions will be unavailable until you add the file.", MODEL_PATH)
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

# Try to read states used in training (from the pipeline's OneHotEncoder)
def get_states_from_model():
    try:
        if model is None:
            raise RuntimeError("model is not loaded")
        ohe = model.named_steps['prep'].named_transformers_['cat']
        if hasattr(ohe, 'categories_'):
            return list(ohe.categories_[0])
    except Exception:
        logger.debug("Could not introspect model for trained states; using fallback.")
    # Fallback to common states in 50_Startups dataset
    return ['New York', 'California', 'Florida']

TRAINED_STATES = get_states_from_model()

# Utility: safely parse numeric values from form/json
def to_float(x, default=None):
    """Safely convert a value to float. Accepts strings with commas.

    Returns default if conversion fails or input is falsy.
    """
    if x is None:
        return default
    try:
        if isinstance(x, str):
            x = x.strip().replace(',', '')
            if x == '':
                return default
        return float(x)
    except Exception:
        return default

def validate_state(state):
    """Return True if state is known from training metadata."""
    if not state:
        return False
    return state in TRAINED_STATES

def build_input_df(rd_spend, admin_spend, mkt_spend, state):
    """Build a DataFrame with the correct column names for model prediction."""
    # Column names must match training
    return pd.DataFrame([{
        'R&D Spend': rd_spend,
        'Administration': admin_spend,
        'Marketing Spend': mkt_spend,
        'State': state
    }])

@app.route('/', methods=['GET'])
def home():
    """Render the main page with the prediction form."""
    try:
        return render_template('index.html', states=TRAINED_STATES, prediction=None, error=None)
    except Exception as e:
        # Log full exception and return a simple diagnostic message so browser shows something useful.
        logger.exception("Failed to render index.html")
        # Provide brief info to the client (avoid stack traces in production)
        return (f"Internal Server Error while rendering template: {e}"), 500

@app.errorhandler(500)
def handle_500(err):
    """Handle internal server errors gracefully."""
    # Log the original exception if available
    logger.exception("Unhandled exception: %s", err)
    return ("Internal Server Error"), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests from both JSON API and form submissions."""
    # Check if model is available first
    if model is None:
        msg = "Prediction model not available on server. Please add the model file."
        if request.is_json:
            return jsonify(error=msg), 503
        return render_template('index.html', states=TRAINED_STATES,
                               prediction=None, error=msg), 503

    # Handle JSON and Form submissions
    if request.is_json:
        data = request.get_json() or {}
        rd   = to_float(data.get('R&D Spend') or data.get('rd_spend'))
        admin= to_float(data.get('Administration') or data.get('administration'))
        mkt  = to_float(data.get('Marketing Spend') or data.get('marketing_spend'))
        state= data.get('State') or data.get('state')
        
        if None in [rd, admin, mkt] or not state:
            return jsonify(error="Missing/invalid inputs"), 400
        if not validate_state(state):
            return jsonify(error=f"Unknown state '{state}'. Valid states: {TRAINED_STATES}"), 400
        
        X = build_input_df(rd, admin, mkt, state)
        try:
            pred = float(model.predict(X)[0])
            return jsonify(predicted_profit=pred)
        except Exception as e:
            logger.exception("Prediction failed for JSON request")
            return jsonify(error=f"Prediction failed: {e}"), 500
    
    # Handle form submission
    rd    = to_float(request.form.get('rd_spend'))
    admin = to_float(request.form.get('admin_spend'))
    mkt   = to_float(request.form.get('marketing_spend'))
    state = request.form.get('state')

    if None in [rd, admin, mkt] or not state:
        return render_template('index.html', states=TRAINED_STATES,
                               prediction=None, error="Please fill all fields with valid numbers.")

    if not validate_state(state):
        return render_template('index.html', states=TRAINED_STATES,
                               prediction=None, error=f"Unknown state '{state}'. Please select a valid state.")

    X = build_input_df(rd, admin, mkt, state)
    try:
        pred = float(model.predict(X)[0])
        pred_display = f"${pred:,.2f}"
        return render_template('index.html', states=TRAINED_STATES, prediction=pred_display, error=None)
    except Exception as e:
        logger.exception("Prediction failed for form submission")
        # Don't expose internal traceback to end user
        return render_template('index.html', states=TRAINED_STATES,
                               prediction=None, error="Prediction failed. Please try different inputs or contact the administrator.")

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    status = "ok" if model is not None else "degraded"
    return jsonify(status=status, states=TRAINED_STATES)

if __name__ == '__main__':
    # Create a models directory if it doesn't exist
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    # debug should be enabled explicitly via FLASK_DEBUG=1 in development
    debug_mode = os.environ.get('FLASK_DEBUG', '0') == '1'
    port = int(os.environ.get('PORT', 5000))
    
    app.run(host='0.0.0.0', port=port, debug=debug_mode)