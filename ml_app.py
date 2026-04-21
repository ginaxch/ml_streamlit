# ml_app.py

import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.title("Iris Flower Species Predictor")

# Load dataset
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    return df, iris.target_names

df, target_names = load_data()

# Train model
X = df.iloc[:, :-1]
y = df["species"]

model = RandomForestClassifier()
model.fit(X, y)

# Initialize session state
if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame({
        'sepal length (cm)': [],
        'sepal width (cm)': [],
        'petal length (cm)': [],
        'petal width (cm)': [],
        'predicted species': []
    })

st.write("Enter values for input features:")

# Input form
with st.form("prediction_form"):
    sepal_length = st.slider(
        "Sepal length",
        float(df['sepal length (cm)'].min()),
        float(df['sepal length (cm)'].max())
    )

    sepal_width = st.slider(
        "Sepal width",
        float(df['sepal width (cm)'].min()),
        float(df['sepal width (cm)'].max())
    )

    petal_length = st.slider(
        "Petal length",
        float(df['petal length (cm)'].min()),
        float(df['petal length (cm)'].max())
    )

    petal_width = st.slider(
        "Petal width",
        float(df['petal width (cm)'].min()),
        float(df['petal width (cm)'].max())
    )

    submitted = st.form_submit_button("Predict")

    if submitted:
        input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
        prediction = model.predict(input_data)
        predicted_species = target_names[prediction[0]]

        # Add row
        new_row = pd.DataFrame([{
            'sepal length (cm)': sepal_length,
            'sepal width (cm)': sepal_width,
            'petal length (cm)': petal_length,
            'petal width (cm)': petal_width,
            'predicted species': predicted_species
        }])

        st.session_state.df = pd.concat(
            [st.session_state.df, new_row],
            ignore_index=True
        )

        st.success(f"Predicted species: {predicted_species}")

# Show results
st.write("Prediction history:")
st.dataframe(st.session_state.df)