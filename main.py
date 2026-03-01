import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🧠",
    layout="centered"
)

# -------------------------------
# Custom CSS Styling
# -------------------------------
st.markdown("""
    <style>
        .main {
            background-color: #0f172a;
        }
        .stTextInput>div>div>input {
            background-color: #1e293b;
            color: white;
        }
        .prediction-box {
            padding: 20px;
            background: linear-gradient(135deg, #6366f1, #8b5cf6);
            border-radius: 15px;
            text-align: center;
            font-size: 22px;
            font-weight: bold;
            color: white;
        }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Load Model and Files
# -------------------------------
@st.cache_resource
def load_files():
    model = load_model("lstm_model.h5")
    
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
        
    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)
        
    return model, tokenizer, max_len

model, tokenizer, max_len = load_files()

# -------------------------------
# Title
# -------------------------------
st.markdown("<h1 style='text-align:center; color:white;'>🧠 Next Word Predictor</h1>", unsafe_allow_html=True)
st.write("")
st.write("### Type your sentence below:")

# -------------------------------
# Input
# -------------------------------
input_text = st.text_input("Enter Text")

num_words = st.slider("How many words to predict?", 1, 5, 1)

# -------------------------------
# Prediction Logic
# -------------------------------
def predict_next_words(text, num_words):
    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([text])[0]
        token_list = pad_sequences([token_list], maxlen=max_len-1, padding='pre')
        
        predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)
        
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break
                
        text += " " + output_word
        
    return text

# -------------------------------
# Button
# -------------------------------
if st.button("Predict 🚀"):
    if input_text.strip() != "":
        result = predict_next_words(input_text, num_words)
        
        st.markdown(
            f"<div class='prediction-box'>{result}</div>",
            unsafe_allow_html=True
        )
    else:
        st.warning("Please enter some text first.")