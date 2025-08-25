import streamlit as st
import pandas as pd
import numpy as np
from os import path
import pickle

st.title("Flower Species Predictor")

# User inputs
sepal_length = st.number_input("Sepal length", min_value=4.3, max_value=7.9, value=4.3, step=0.1)
sepal_width  = st.number_input("Sepal width", min_value=2.0, max_value=4.4, value=2.0, step=0.1)
petal_length = st.number_input("Petal length", min_value=1.0, max_value=6.9, value=1.0, step=0.1)
petal_width  = st.number_input("Petal width", min_value=0.1, max_value=2.5, value=0.1, step=0.1)

# Prepare dataframe
user_input = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=['sepal_length','sepal_width','petal_length','petal_width']
)

# Load model
model_path = path.join("Model","iris_classifier.pkl")
with open(model_path, 'rb') as file:
    iris_predictor = pickle.load(file)

st.write("User Input:", user_input)

dict_species={0:'setosa',1:'versicolor',2:'virginica'}


if st.button("Predict Species"):
    if((petal_width==None) or (sepal_length==None) or (sepal_length==None) or (sepal_width==None)):
        # will be executed when any of the values is not entered properly
        st.write("Please fill all values")
    else:
        #prediction can be done here
        predicted_species = iris_predictor.predict(user_input)
        #predicted_species[0] will give the value in the data frame
        #we use that value to find the corresponding species from the dictionary 'dict_species'
        st.write("The Species is ",dict_species[predicted_species[0]])

