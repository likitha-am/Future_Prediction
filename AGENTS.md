# AGENTS.md - Career Prediction ML Project

## Project Overview

This repository contains a machine learning-powered career prediction application that uses ensemble learning (XGBoost + SVM) to predict future career paths based on user inputs. The application features a Streamlit web interface for easy interaction.

---

## Recent Updates

### Commit: `fe3dd0d` - Delete saved_models directory (2025-04-05)
**Author:** likitha-am

This commit represents the initial project setup after reorganization. Key changes include:

#### ✅ Core Application Files Added
- **app.py** - Streamlit web application with interactive UI for career prediction
  - Uses Streamlit components (sliders, selectboxes) for user input
  - Real-time prediction with error handling
  - Clean, user-friendly interface with emojis and success/error messages

#### 🤖 Machine Learning Models & Artifacts
- **career_model.pkl** (6.5 MB) - Primary trained ensemble model
- **trained_model.pkl** (6.5 MB) - Backup/alternative trained model
- **tfidf.pkl** - TF-IDF vectorizer for text feature processing (subjects field)
- **scaler.pkl** - StandardScaler for numerical feature normalization
- **label_encoder.pkl** - LabelEncoder for target career classes
- **ohe_encoders.pkl** - OneHotEncoder objects for categorical features

#### 📊 Dataset
- **xceldoc.csv** (499 records) - Cleaned training dataset with features including:
  - Demographics: Age, Gender, Birth Month
  - Education: Highest Level, Academic Performance, Preferred Subjects
  - Experience: Extracurricular Activities, Work Experience, Leadership
  - Preferences: Work Environment, Risk-Taking, Tech-Savviness
  - Personal: Financial Stability, Motivation, Social Skills
  - Misc: Favorite Color, Water Intake, Music Genre, Siblings

#### 📝 Documentation & Dependencies
- **README.md** - Comprehensive project documentation
  - Setup instructions
  - Feature descriptions
  - Technology stack details
- **requirements.txt** - Python dependencies with pinned versions:
  - pandas 2.2.2
  - numpy 1.26.4
  - scikit-learn 1.4.1.post1
  - xgboost 2.0.3
  - joblib 1.4.2
  - streamlit 1.33.0
  - scipy 1.13.0

---

## Technical Architecture

### Input Features (8 primary inputs)
1. **Age** - Slider (10-40 years)
2. **Highest Education Level** - Dropdown (High School, Under Graduate, etc.)
3. **Preferred Subjects** - Dropdown (Science, Arts, Commerce, etc.)
4. **Academic Performance** - Slider (0.0-10.0 CGPA/%)
5. **Preferred Work Environment** - Dropdown (Corporate, Startup, Research, etc.)
6. **Risk-Taking Ability** - Slider (1-10 scale)
7. **Tech-Savviness** - Dropdown (Good Coding, Basic, etc.)
8. **Financial Stability** - Slider (1-10 scale)

### Data Processing Pipeline
```
User Input → Feature Preprocessing → Model Prediction → Career Output
```

#### Preprocessing Steps:
1. **Numerical Features** → StandardScaler normalization (age, performance, risk, finance)
2. **Text Features** → TF-IDF vectorization (subjects field)
3. **Categorical Features** → One-Hot Encoding (education, work environment, tech level)
4. **Feature Concatenation** → Sparse matrix concatenation using scipy.sparse.hstack
5. **Prediction** → Ensemble model inference
6. **Output** → Label decoding to career name

### Predicted Career Categories
Examples include:
- Software Engineer
- Data Scientist
- Entrepreneur
- Teacher
- Artist
- Government Officer
- ... and more

---

## Project Structure

```
Future_Prediction/
├── app.py                    # Streamlit web application
├── career_model.pkl          # Main trained model (6.5 MB)
├── trained_model.pkl         # Alternative/backup model (6.5 MB)
├── tfidf.pkl                 # TF-IDF vectorizer
├── scaler.pkl                # StandardScaler for numerical features
├── label_encoder.pkl         # Target label encoder
├── ohe_encoders.pkl          # Categorical feature encoders
├── xceldoc.csv               # Training dataset (499 records)
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
└── AGENTS.md                 # This file (commit history & changes)
```

---

## How to Run

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Future_Prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the application**
   ```bash
   streamlit run app.py
   ```

4. **Access the web interface**
   - Open browser to `http://localhost:8501`
   - Enter your details in the form
   - Click "🔮 Predict My Career" button
   - View your predicted career path

---

## Development Notes

### Model Training
- The repository includes pre-trained model files (`.pkl` artifacts)
- Original training script mentioned in README: `model_training.py` (not currently in repo)
- Models use ensemble approach combining XGBoost and SVM algorithms
- Training data: 499 samples from `xceldoc.csv`

### Future Improvements
Potential areas for enhancement:
- Add model retraining capability
- Include confidence scores in predictions
- Add visualization of feature importance
- Implement A/B testing between career_model.pkl and trained_model.pkl
- Add more career categories
- Expand dataset for better generalization
- Add unit tests and CI/CD pipeline
- Deploy to cloud platform (Streamlit Cloud, Heroku, AWS)

---

## Technology Stack

- **Language:** Python 3.x
- **ML Framework:** scikit-learn, XGBoost
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy, SciPy
- **Model Persistence:** Joblib
- **Feature Engineering:** TfidfVectorizer, OneHotEncoder, StandardScaler, LabelEncoder

---

## License

This project is free and open-source.

---

## Contributors

- **likitha-am** (amlikitha520@gmail.com) - Project author and maintainer

---

**Last Updated:** 2025-11-15  
**Last Commit Analyzed:** fe3dd0d (2025-04-05)  
**Total Commits Analyzed:** 1
