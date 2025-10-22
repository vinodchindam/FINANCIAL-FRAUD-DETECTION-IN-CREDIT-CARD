from flask import Flask, request, render_template, redirect, url_for, session, jsonify
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from werkzeug.security import generate_password_hash, check_password_hash
import json


# Initialize the Flask application
app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Secret key for session management

# Load the trained model
model = joblib.load('voting_model.pkl')  # Replace with the correct path to your model file

# Example label encoder, replace with your actual label encoder if necessary
label_encoder = LabelEncoder()

# File to store user data
USER_FILE = 'users.json'

def load_users():
    try:
        with open(USER_FILE, 'r') as f:
            content = f.read().strip()
            return json.loads(content) if content else {}
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}  # Return an empty dict if the JSON is invalid


# Save users to the file
def save_users(users):
    with open(USER_FILE, 'w') as f:
        json.dump(users, f)

@app.route('/')
def home():
    if 'username' in session:
        return redirect(url_for('predict'))
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    users = load_users()
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        if username in users:
            return "User already exists! Please log in."
        
        # Store hashed password
        users[username] = generate_password_hash(password)
        save_users(users)  # Save to file
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    users = load_users()
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        if username in users and check_password_hash(users[username], password):
            session['username'] = username
            return redirect(url_for('predict'))
        else:
            return "Invalid username or password."

    return render_template('login.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        try:
            data = {
                'trans_datetime': [request.form['trans_datetime']],
                'Account_Num': [int(request.form['Account_Num'])],
                'Banking_type': [request.form['Banking_type']],
                'Category': [request.form['Category']],
                'Amount': [float(request.form['Amount'])],
                'Name': [request.form['Name']],
                'Street': [request.form['Street']],
                'City': [request.form['City']],
                'Job': [request.form['Job']],
                'Dob': [request.form['Dob']],
                'Trans_Num': [int(request.form['Trans_Num'])],
                'Lattitude': [float(request.form['Lattitude'])],
                'Longitude': [float(request.form['Longitude'])]
            }

            input_df = pd.DataFrame(data)

            # Preprocessing the data
            input_df['trans_datetime'] = pd.to_datetime(input_df['trans_datetime'], format='%d-%m-%Y %H:%M', errors='coerce')
            input_df['trans_datetime'] = input_df['trans_datetime'].fillna(pd.to_datetime(input_df['trans_datetime'], format='%d-%m-%Y'))

            input_df['Dob'] = pd.to_datetime(input_df['Dob'], format='%Y-%m-%d')
            input_df['Age'] = (pd.to_datetime('today') - input_df['Dob']).dt.days // 365
            input_df['Transaction_hour'] = input_df['trans_datetime'].dt.hour

            input_df.drop(['trans_datetime', 'Dob', 'Name', 'Street', 'City'], axis=1, inplace=True)

            # Label encoding
            input_df['Banking_type'] = label_encoder.fit_transform(input_df['Banking_type'])
            input_df['Category'] = label_encoder.fit_transform(input_df['Category'])
            input_df['Job'] = label_encoder.fit_transform(input_df['Job'])

            # Make the prediction
            prediction = model.predict(input_df)

            result = 'Fraud Detected' if prediction[0] == 1 else 'Not Fraud'
            return render_template('predict.html', prediction_text=f'Prediction: {result}')

        except Exception as e:
            return jsonify({"error": str(e)}), 400

    return render_template('predict.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(debug=True)
