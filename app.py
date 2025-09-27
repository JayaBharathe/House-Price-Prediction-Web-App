from flask import Flask, request, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('model.pkl')

# Load expected feature columns
feature_columns = joblib.load('feature_columns.pkl')

# Load dataset to get list of locations
df = pd.read_csv('housing.csv')
locations = list(df['location'].unique())

@app.route('/')
def home():
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    # Get input from user
    area = float(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    age = float(request.form['age'])
    location = request.form['location']

    # Create input DataFrame with all columns
    input_df = pd.DataFrame(columns=feature_columns)
    input_df.loc[0] = 0

    # Fill numeric features
    input_df.loc[0, 'area'] = area
    input_df.loc[0, 'bedrooms'] = bedrooms
    input_df.loc[0, 'age'] = age

    # Fill location one-hot encoding
    location_col = f'location_{location}'
    if location_col in input_df.columns:
        input_df.loc[0, location_col] = 1

    # Predict
    prediction = model.predict(input_df)[0]
    output = round(prediction, 2)

    return render_template('index.html', prediction_text=f"Estimated House Price: ${output}", locations=locations)

if __name__ == "__main__":
    app.run(debug=True)
