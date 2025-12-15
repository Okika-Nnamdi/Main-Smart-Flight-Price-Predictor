Smart Flight Price Predictor
🚀 Overview
This project provides a real-time estimation of flight prices based on user-input parameters (date, route, stops, and airline). The application is built entirely using Streamlit, functioning as an all-in-one solution that combines the user interface, data preprocessing, and the Machine Learning prediction model into a single application.

✨ Features
Interactive UI: Intuitive and visually appealing web interface designed with a soft, pastel aesthetic for easy parameter selection.

Integrated Architecture: The user interface, data preprocessing, and model prediction are seamlessly handled within a single Streamlit script (app.py), making it simple to deploy.

Feature Engineering: Includes robust, custom-defined preprocessing functions to convert raw user inputs (dates, times, and categorical strings) into the specific numerical feature matrix expected by the model.

Reproducible Pipeline: Includes the original training notebook and dataset for complete project documentation.

📁 Project Structure
This project requires the following files to run correctly:

flight-price-predictor/
├── data/
│   └── flight_price_data.csv        # The raw dataset used for training the model.
├── notebooks/
│   └── flight_price_model_training.ipynb # Jupyter/Colab notebook containing the ETL and training code.
├── app.py                      # The main Streamlit Application script.
├── flight_price_predictor.pkl  # Trained ML Model object (e.g., Random Forest Regressor).
├── model_features.pkl          # List/Array of feature columns used during model training (CRITICAL for correct prediction).
└── README.md                   # Project documentation (this file).
Note on Data: The flight_price_data.csv file may be large. It contains approximately [X] rows and [Y] columns used for training.

🧠 Model Details
The flight_price_predictor.pkl file contains a trained Machine Learning Regressor (e.g., Random Forest or Gradient Boosting Regressor). This model was trained on the features defined in model_features.pkl to predict the continuous price target variable.

⚙️ Prerequisites
You must have Python 3.8+ installed.

🐍 Environment Setup (Recommended)
Before installing dependencies, it is best practice to create and activate a virtual environment:

Create a virtual environment:

Bash

python -m venv .venv
Activate the environment:

Windows: .venv\Scripts\activate

macOS/Linux: source .venv/bin/activate

📦 Install Dependencies
Install the required libraries:

Option A: Using a requirements file (Best practice, assuming you create a requirements.txt file listing all dependencies):

Bash

pip install -r requirements.txt
Option B: Manual Installation (If you don't use a requirements file):

Bash

pip install pandas joblib streamlit numpy
▶️ How to Run the Application
Once your environment is set up and the model files are in place:

Run the Streamlit Application: Open your terminal in the project directory and execute the following command:

Bash

streamlit run app.py
The application will automatically launch in your default web browser, typically at http://localhost:8501, providing the interactive interface.