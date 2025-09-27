import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
df = pd.read_csv('housing.csv')

# One-hot encode location
df = pd.get_dummies(df, columns=['location'], drop_first=False)

# Split features and target
X = df.drop('price', axis=1)
y = df['price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'model.pkl')

# Save feature columns
feature_columns = X.columns.tolist()
joblib.dump(feature_columns, 'feature_columns.pkl')

print("Model and feature columns saved successfully!")
