import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
import os

# Create a simple test dataset
data = pd.DataFrame({
    'R&D Spend': [1000, 2000, 3000],
    'Administration': [800, 1200, 1600],
    'Marketing Spend': [2000, 3000, 4000],
    'State': ['New York', 'California', 'Florida'],
    'Profit': [500, 750, 1000]
})

# Define preprocessing
numeric_features = ['R&D Spend', 'Administration', 'Marketing Spend']
categorical_features = ['State']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(sparse=False, handle_unknown='error'), categorical_features)
    ])

# Create pipeline
model = Pipeline([
    ('prep', preprocessor),
    ('regressor', LinearRegression())
])

# Fit the pipeline
X = data.drop('Profit', axis=1)
y = data['Profit']
model.fit(X, y)

# Save the model
MODEL_PATH = os.path.join('models', 'startup_profit_model.pkl')
joblib.dump(model, MODEL_PATH)
print(f'Created test model at {MODEL_PATH}')