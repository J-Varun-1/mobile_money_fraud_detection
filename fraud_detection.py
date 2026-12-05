import pandas as pd
import streamlit as st
import joblib

model = joblib.load("Fraud_detection_pipeline.pkl")

st.title("Fraud Detection Prediction App")

st.markdown("please enter the transaction details and use the redict button!!")

st.divider()

transaction_type = st.selectbox("Transactioin Type",["PAYMENT","TRANSFER","CASH_OUT","CASH_IN"])
amount = st.number_input("Amount",min_value = 0.0, value=1000.0)
oldbalanceOrg = st.number_input("old_balance (sender)",min_value = 0.0,value = 10000.0)
newbalanceOrig = st.number_input("New balance (sender)",min_value=0.0, value=9000.0)
oldbalanceDest = st.number_input("old balance (receiver)",min_value=0.0,value=0.0)
newbalanceDest = st.number_input("new balance (receiver)",min_value=0.0,value=0.0)

if st.button("Predict"):
    input_data = pd.DataFrame([{
        "type" : transaction_type,
        "amount": amount,
        "oldbalanceOrg" : oldbalanceOrg,
        "newbalanceOrig" : newbalanceOrig,
        "oldbalanceDest" : oldbalanceDest,
        "newbalanceDest" : newbalanceDest,
    }])
    input_data["balancedifforg"] = input_data["oldbalanceOrg"] - input_data["newbalanceOrig"]
    input_data["balancediffdest"] = input_data["newbalanceDest"] - input_data["oldbalanceDest"]
    prediction = model.predict_proba(input_data)[0][1]

    st.write(f"Prediction : {prediction:.2%}")
    if prediction > 0.85:
        st.error("this transaction maybe fraud")
    else:
        st.success("this transaction looks legit")
