import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Page title
st.title("Adult Income Prediction")

st.write("Enter employee details below:")

# User Inputs
age = st.number_input("Age", min_value=1, max_value=100, value=25)

workclass = st.selectbox(
    "Workclass",
    [
        "Private",
        "Self-emp-not-inc",
        "Self-emp-inc",
        "Federal-gov",
        "Local-gov",
        "State-gov",
        "Without-pay",
        "Never-worked"
    ]
)

fnlwgt = st.number_input("Final Weight (fnlwgt)", min_value=1, value=100000)

education = st.selectbox(
    "Education",
    [
        "Bachelors",
        "HS-grad",
        "11th",
        "Masters",
        "9th",
        "Some-college",
        "Assoc-acdm",
        "Assoc-voc",
        "Doctorate"
    ]
)

educational_num = st.number_input(
    "Education Number",
    min_value=1,
    max_value=20,
    value=10
)

marital_status = st.selectbox(
    "Marital Status",
    [
        "Married-civ-spouse",
        "Divorced",
        "Never-married",
        "Separated",
        "Widowed"
    ]
)

occupation = st.selectbox(
    "Occupation",
    [
        "Tech-support",
        "Craft-repair",
        "Other-service",
        "Sales",
        "Exec-managerial",
        "Prof-specialty",
        "Handlers-cleaners",
        "Machine-op-inspct",
        "Adm-clerical"
    ]
)

relationship = st.selectbox(
    "Relationship",
    [
        "Wife",
        "Own-child",
        "Husband",
        "Not-in-family",
        "Other-relative",
        "Unmarried"
    ]
)

race = st.selectbox(
    "Race",
    [
        "White",
        "Black",
        "Asian-Pac-Islander",
        "Amer-Indian-Eskimo",
        "Other"
    ]
)

gender = st.selectbox(
    "Gender",
    [
        "Male",
        "Female"
    ]
)

capital_gain = st.number_input("Capital Gain", min_value=0, value=0)

capital_loss = st.number_input("Capital Loss", min_value=0, value=0)

hours_per_week = st.number_input(
    "Hours per Week",
    min_value=1,
    max_value=100,
    value=40
)

native_country = st.selectbox(
    "Native Country",
    [
        "United-States",
        "India",
        "Pakistan",
        "Canada",
        "Mexico",
        "England"
    ]
)

# Predict Button
if st.button("Predict Income"):

    try:

        # Create input dictionary
        input_dict = {
            "age": age,
            "workclass": workclass,
            "fnlwgt": fnlwgt,
            "education": education,
            "educational-num": educational_num,
            "marital-status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "gender": gender,
            "capital-gain": capital_gain,
            "capital-loss": capital_loss,
            "hours-per-week": hours_per_week,
            "native-country": native_country
        }


        # Convert to DataFrame
        df = pd.DataFrame([input_dict])

        # Predict
        prediction = model.predict(df)

        # Show result
        st.success(f"Prediction: {prediction[0]}")

    except Exception as e:

        st.error(f"Error: {e}")