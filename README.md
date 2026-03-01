# IT-Helpdesk-Advisory_AI
# 🖥️ IT Helpdesk Advisory System (Machine Learning-Based)

A simple machine learning web application that classifies IT support issues into categories and provides suggested actions.

Built using:
- Python
- Scikit-learn
- TF-IDF (Text Feature Extraction)
- Logistic Regression
- Flask (Backend)
- HTML/CSS (Frontend)

---

## 📌 Project Overview

This project demonstrates the application of machine learning techniques to solve a practical IT support classification problem.

The system:
- Accepts user-described IT issues
- Classifies them into categories (Network, Hardware, Software, Account, Printer)
- Provides suggested troubleshooting actions
- Displays prediction confidence

---

## 🎯 Objectives

- Apply machine learning techniques to a real-world IT problem
- Perform text preprocessing and feature extraction using TF-IDF
- Train and evaluate a classification model
- Visualize performance using a confusion matrix heatmap
- Deploy the model using a Flask web application

---

## 🧠 Machine Learning Model

- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF (unigrams + bigrams)
- Train/Test Split: 80/20
- Evaluation Metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion Matrix (Heatmap)

---

## 🗂 Project Structure
helpdesk_web_app/
│
├── app.py
├── helpdesk_model.pkl
├── tfidf_vectorizer.pkl
├── templates/
│ └── index.html
├── helpdesk_tickets.csv
├── README.md
---

## ⚙ Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/helpdesk_web_app.git
cd helpdesk_web_app


2️⃣ Install dependencies
pip install flask scikit-learn pandas joblib seaborn matplotlib

3️⃣ Run the application
python app.py

Then open: 
http://127.0.0.1:8000/

🖥 Example Usage

Input:
Cannot connect to WiFi

Output:
Predicted Category: Network
Suggested Action: Restart router and check cables.

📊 Model Evaluation
The model achieved high classification accuracy using TF-IDF vectorization and Logistic Regression.
Confusion matrix heatmap was used to visualize prediction performance across categories.

⚠ Limitations
Synthetic dataset
Limited vocabulary coverage
Does not handle very complex IT descriptions
No real-time retraining

🔐 Ethical Considerations
This system is for advisory purposes only
Should not replace professional IT technicians
Predictions may not always be 100% accurate
Should not be used for automated decision-making without validation

🚀 Future Improvements
Larger real-world dataset
Deep learning model (LSTM / BERT)
Deployment to cloud (Render / Railway / Heroku)
Add user authentication
Store ticket logs in a database

👩‍💻 Author
Hannah Faye Panaligan
BSIT Instructor | Developer | ML Enthusiast