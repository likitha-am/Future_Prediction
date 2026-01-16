## Future_Prediction – Career Prediction ML App
## Hackathon Information

This project was developed during the KLE Hackathon, an 8-hour intensive hackathon, focusing on building a practical and intelligent solution within a strict time limit.

## Project Overview

Future_Prediction is a machine learning–based web application that predicts a user’s future career path based on multiple personal, academic, and skill-related factors. The application aims to assist students and professionals in making informed career decisions using data-driven insights.

The model uses an ensemble of XGBoost and Support Vector Machine (SVM) algorithms to improve prediction accuracy. A Streamlit-based web interface allows users to interact with the model easily.

## Key Features

Career prediction using machine learning

Ensemble model combining XGBoost and SVM

User-friendly Streamlit web interface

Supports both numerical and text-based inputs

Fast predictions suitable for real-time usage

## Machine Learning Approach

Algorithms Used:

XGBoost

Support Vector Machine (SVM)

Preprocessing Techniques:

TF-IDF Vectorization for text features

OneHotEncoding for categorical data

Standard Scaling for numerical features

Label Encoding for target classes

🛠️ Technology Stack

Programming Language: Python

Libraries & Frameworks:

Scikit-learn

XGBoost

Streamlit

Pandas

NumPy

📂 Project Structure
Future_Prediction/

├── model_training.py

├── app.py

├── xceldoc.csv

├── trained_model.pkl

├── tfidf_vectorizer.pkl

├── scaler.pkl

├── label_encoder.pkl

├── ohe_objects.pkl

├── requirements.txt

└── README.md

## Output

The application predicts a suitable career path such as:

Software Engineer

Data Scientist

Entrepreneur

Teacher

Artist

And more

## Learning Outcomes

Practical implementation of ML ensemble models

Feature engineering and preprocessing

Building ML-powered web applications using Streamlit

Working under time constraints in a hackathon environment

## Future Enhancements

Integration of more career options

Improved dataset and feature expansion

Model explainability using SHAP

Cloud deployment for wider accessibility
