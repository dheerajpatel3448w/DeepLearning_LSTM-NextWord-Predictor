# 🧠 Next Word / Sentence Predictor (LSTM Based)

An AI-powered Next Word Prediction Web App built using **LSTM (Long Short-Term Memory)** deep learning model and deployed with **Streamlit**.

This project predicts the next word(s) based on user input text using a trained language model.

---

## 🚀 Features

- LSTM-based Deep Learning Model
- Predicts next word(s) from input sequence
- Adjustable number of predicted words
- Clean and interactive Streamlit UI
- Fast inference using cached model loading
- Fully reproducible environment using requirements.txt

---

## 🧠 Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- Pickle (for tokenizer & sequence length)

---

📊 Dataset Information

Dataset: quote.csv

Total Sentences: ~3,000

Domain: Quotes / Short Text Sequences

Preprocessing: Tokenization + Sequence Padding

Training Objective: Next-word prediction

“Due to limited dataset size, the model may generate repetitive outputs.”

“This project demonstrates sequence modeling concepts rather than large-scale language modeling.”


## 📂 Project Structure


project/
│
├── main.py
├── lstm_model.h5
├── tokenizer.pkl
├── max_len.pkl
├── requirements.txt
└── README.md


---

## ⚙️ Installation Guide

### 1️⃣ Clone Repository

```bash
git clone <your-repo-link>
cd <project-folder>
2️⃣ Create Virtual Environment
python -m venv venv

Activate:

Windows:

venv\Scripts\activate

Mac/Linux:

source venv/bin/activate
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Run Application
streamlit run main.py

The app will open automatically in your browser.

🧠 How It Works

User enters a text sequence.

Text is converted into tokenized sequence using saved tokenizer.

Sequence is padded to match training input length.

LSTM model predicts probability distribution of next word.

Highest probability word is selected (argmax).

Word is appended to input text.

Process repeats for desired number of predictions.

📊 Model Details

Model Type: LSTM (Recurrent Neural Network)

Loss Function: Categorical Crossentropy

Output Layer: Softmax

Prediction Strategy: Greedy (Argmax)

🔮 Future Improvements

Temperature-based sampling for creative predictions

Top-k prediction display

Model probability visualization

Deploy on Streamlit Cloud

Convert to .keras format

Add sentence-level generation

📌 Author

Dheeraj Patel
IT Student | AI Enthusiast

GitHub: https://github.com/dheerajpatel3448w

LinkedIn: https://www.linkedin.com/in/dheeraj-patel-a42901344