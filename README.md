# AI Companion for Personalized Healthcare System

An educational machine-learning web application that predicts possible health conditions based on user-selected symptoms and provides related informational recommendations.

## 📌 Project Overview

The AI Companion for Personalized Healthcare System is a machine-learning-based application developed to demonstrate how artificial intelligence can be used to analyze symptoms and provide possible disease predictions.

The application allows users to select symptoms and uses a trained Random Forest model to predict a possible health condition. It then displays related information such as disease description, precautions, diet information, and workout recommendations.

> **Disclaimer:** This project is developed for educational and demonstration purposes only. It is not a substitute for professional medical diagnosis, treatment, or advice.

## ✨ Features

* 🔍 Symptom-based disease prediction
* 🩺 Disease information and description
* 💊 Informational prescription-related data
* ⚠️ Precaution recommendations
* 🥗 Diet recommendations
* 🏃 Workout recommendations
* 🖥️ Interactive web interface using Streamlit
* 🤖 Machine-learning-based prediction

## 🛠️ Technologies Used

* **Programming Language:** Python
* **Web Framework:** Streamlit
* **Machine Learning:** Scikit-learn
* **Data Processing:** Pandas, NumPy
* **Model:** Random Forest Classifier
* **Development:** Jupyter Notebook
* **Version Control:** Git and GitHub

## 🧠 Machine Learning Approach

The project follows the following workflow:

```text
User Symptoms
      ↓
Data Processing
      ↓
Feature Representation
      ↓
Random Forest Model
      ↓
Disease Prediction
      ↓
Related Health Information
```

### Model

A Random Forest classification model is used to predict the possible disease based on the symptoms selected by the user.

The model was trained using the project's symptom and disease dataset and saved as:

```text
random_forest.pkl
```

## 📂 Project Structure

```text
AI-Companion-Healthcare-System/
│
├── app.py
├── disease_detection.ipynb
├── diseases.csv
├── symptoms.csv
├── random_forest.pkl
├── requirements.txt
├── .gitignore
├── README.md
└── screenshots/
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Rajeswarikolla135/AI-Companion-Healthcare-System.git
```

### 2. Navigate to the project directory

```bash
cd AI-Companion-Healthcare-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Dataset

The project uses datasets containing information about symptoms and associated health conditions.

The data is used for:

* Symptom representation
* Disease classification
* Disease descriptions
* Precautions
* Diet recommendations
* Workout recommendations

## 📓 Jupyter Notebook

The repository also contains:

```text
disease_detection.ipynb
```

The notebook contains the machine-learning development and experimentation process.

## 📸 Application Screenshots

Screenshots of the application's main pages and prediction results can be added here.

Example:

```text
screenshots/
├── home.png
├── prediction.png
└── recommendations.png
```

## 🎯 Project Objectives

* Demonstrate the application of machine learning to a real-world-inspired problem.
* Develop an interactive healthcare information prototype.
* Apply data preprocessing and classification techniques.
* Integrate a trained machine-learning model into a web application.
* Provide users with easily accessible informational recommendations.

## 🔮 Future Improvements

* Improve model performance using additional and higher-quality datasets.
* Add model comparison and evaluation dashboards.
* Add user authentication.
* Deploy the application using a cloud platform.
* Add explainable AI techniques to show why a prediction was made.
* Integrate professionally validated medical information.
* Improve accessibility and multilingual support.

## 👩‍💻 Author

**Kolla Rajeswari**

Computer Science and Engineering Graduate

Interested in:

* Python
* Artificial Intelligence
* Machine Learning
* Data Science
* Software Development

## ⚠️ Disclaimer

This application is an educational machine-learning project and should not be used for medical diagnosis or treatment decisions. Users should consult qualified healthcare professionals for medical advice.
