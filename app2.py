# loan_app.py
import gradio as gr
import numpy as np
import joblib

# Load model
model = joblib.load("loan_model.pkl")

# Prediction function
def predict_loan(age, income, loan_amount, credit_score):
    test_input = np.array([[age, income, loan_amount, credit_score]])
    prediction = model.predict(test_input)[0]
    return "✅ Loan Approved" if prediction == 1 else "❌ Loan Rejected"

# Inputs with better UI
age_slider = gr.Slider(18, 70, step=1, label="👤 Age (years)")
income_slider = gr.Slider(10, 200, step=1, label="💰 Income (in $1000)")
loan_slider = gr.Slider(5, 100, step=1, label="🏦 Loan Amount (in $1000)")
credit_slider = gr.Slider(300, 850, step=10, label="📊 Credit Score")

# Interface
demo = gr.Interface(
    fn=predict_loan,
    inputs=[age_slider, income_slider, loan_slider, credit_slider],
    outputs=gr.Textbox(label="Prediction Result"),
    title="🏦 Loan Approval Prediction",
    description="""
    ### Enter Customer Details Below  
    This model predicts **Loan Approval (Approved / Rejected)** based on:  
    - Age  
    - Annual Income  
    - Loan Amount Requested  
    - Credit Score  
    """
)

demo.launch()

