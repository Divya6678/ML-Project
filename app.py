import streamlit as st
import numpy as np
import pickle

# Load model & encoder
model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("encoder.pkl", "rb"))

st.title("🎬 Movie Success Prediction")
st.write("Predict whether a movie will be a HIT or FLOP")

# Inputs
budget = st.number_input("Budget (USD)", min_value=1000000)
runtime = st.number_input("Runtime (minutes)", min_value=60)
popularity = st.number_input("Popularity Score", min_value=0.0)

genre = st.selectbox("Genre", le.classes_)

if st.button("Predict"):
    genre_encoded = le.transform([genre])[0]

    input_data = np.array([[budget, runtime, popularity, genre_encoded]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("🎉 This Movie is likely to be a HIT!")
    else:
        st.error("💀 This Movie is likely to FLOP.")