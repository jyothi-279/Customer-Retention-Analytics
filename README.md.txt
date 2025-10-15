# Customer Churn Prediction for a Telecom Company

## Project Overview
This project aims to predict customer churn for a fictional telecom company using a machine learning model. The goal is to identify customers who are likely to cancel their service, allowing the business to proactively offer them incentives. The model was built using Python and Scikit-learn, and it achieves a reliable accuracy of approximately 79%.

## Key Findings from Data Analysis
- Customers with **month-to-month contracts** are significantly more likely to churn.
- Customers who do **not have tech support** also have a much higher churn rate.
- These insights suggest that promoting longer-term contracts and improving tech support access could be effective strategies for customer retention.

## Model
- The final model is a **Random Forest Classifier**.
- Its performance was rigorously evaluated using **5-fold cross-validation**, resulting in a stable and consistent average accuracy of **78.88%**.

## How to Run
1. Clone the repository.
2. Set up a virtual environment: `python -m venv venv`
3. Activate the environment and install dependencies: `pip install -r requirements.txt`
4. Run the `Churn-Analysis.ipynb` notebook.