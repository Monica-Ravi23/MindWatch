# 🧠 MindWatch: Early Mental Health Signal Detection using NLP

## 🚀 Overview
MindWatch is an NLP-based machine learning prototype designed to analyze textual inputs and detect early mental health signals such as anxiety, depression, stress, or neutral states.

The goal is to assist in early-stage mental health awareness by identifying emotional patterns in user-generated text.

---

## 🎯 Problem Statement
Mental health issues often go unnoticed in early stages. This project aims to leverage Natural Language Processing (NLP) to:
- Detect emotional signals from text
- Classify mental states
- Provide a foundation for AI-assisted mental health tools

---

## 📊 Dataset
This project uses a Kaggle emotion dataset with train, test, and validation splits.

### Label Mapping:
- sadness → depression
- fear → anxiety
- anger → stress
- joy → neutral

---

## 🛠️ Tech Stack
- Python
- Pandas
- scikit-learn
- Gradio
- TextBlob
- Matplotlib
- Joblib

---

## ⚙️ Features
- Text preprocessing pipeline
- TF-IDF vectorization
- Machine Learning classification model
- Model evaluation with confusion matrix
- Interactive UI for predictions
- Lightweight and deployable

---

## 📂 Project Structure
MindWatch/
├── app.py
├── preprocess_data.py
├── train_model.py
├── evaluate_model.py
├── requirements.txt
├── README.md
├── data/
├── models/
└── outputs/

---

## ▶️ How to Run Locally

```bash
git clone https://github.com/your-username/mindwatch.git
cd mindwatch
pip install -r requirements.txt
python app.py

📈 Model Pipeline
Data Cleaning & Preprocessing
Feature Extraction using TF-IDF
Model Training (Scikit-learn)
Evaluation using accuracy & confusion matrix
Interactive UI for predictions

🌐 Live Demo

link:

🔮 Future Improvements
Deep Learning models (LSTM / BERT)
Real-time sentiment tracking
Multilingual support
Personalized mental health suggestions

⚠️ Disclaimer

This project is for educational and research purposes only and is not a substitute for professional mental health diagnosis.

👩‍💻 Author

Monica R
AWS Cloud Club Captain | Cloud & AI Enthusiast