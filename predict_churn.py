import pickle
import pandas as pd

# --- Load the Saved Model ---
print("Loading the churn prediction model...")
# Make sure 'churn_model.pkl' is in the same folder as this script.
try:
    with open('churn_model.pkl', 'rb') as file:
        model = pickle.load(file)
    print("Model loaded successfully!")
except FileNotFoundError:
    print("\n--- ERROR ---")
    print("The 'churn_model.pkl' file was not found.")
    print("Please make sure the model file is in the same directory as this script.")
    exit()


def get_user_input():
    """Gets all the required features from the user via the command line."""
    
    print("\nPlease enter the customer details (or press Ctrl+C to exit):")
    
    # --- Helper function for number inputs ---
    def get_numeric_input(prompt):
        while True:
            try:
                return float(input(prompt))
            except ValueError:
                print("Invalid input. Please enter a number.")
            except KeyboardInterrupt:
                print("\nExiting application.")
                exit()

    # --- Collect all inputs ---
    data = {
        'gender': input("Gender (e.g., Male, Female): "),
        'SeniorCitizen': int(get_numeric_input("Is the customer a Senior Citizen? (1 for Yes, 0 for No): ")),
        'Partner': input("Does the customer have a partner? (Yes/No): "),
        'Dependents': input("Does the customer have dependents? (Yes/No): "),
        'tenure': int(get_numeric_input("Tenure in months (e.g., 12): ")),
        'PhoneService': input("Does the customer have phone service? (Yes/No): "),
        'MultipleLines': input("Does the customer have multiple lines? (Yes/No/No phone service): "),
        'InternetService': input("Internet service provider (DSL/Fiber optic/No): "),
        'OnlineSecurity': input("Online security subscription? (Yes/No/No internet service): "),
        'OnlineBackup': input("Online backup subscription? (Yes/No/No internet service): "),
        'DeviceProtection': input("Device protection subscription? (Yes/No/No internet service): "),
        'TechSupport': input("Tech support subscription? (Yes/No/No internet service): "),
        'StreamingTV': input("Streaming TV subscription? (Yes/No/No internet service): "),
        'StreamingMovies': input("Streaming movies subscription? (Yes/No/No internet service): "),
        'Contract': input("Contract type (Month-to-month/One year/Two year): "),
        'PaperlessBilling': input("Paperless billing enabled? (Yes/No): "),
        'PaymentMethod': input("Payment method (e.g., Electronic check, Credit card (automatic)): "),
        'MonthlyCharges': get_numeric_input("Monthly Charges ($): "),
        'TotalCharges': get_numeric_input("Total Charges ($): ")
    }
    
    return pd.DataFrame([data])

def main():
    """Main function to run the prediction app."""
    
    # Get data from user
    new_customer_df = get_user_input()
    
    # Make prediction
    prediction = model.predict(new_customer_df)
    prediction_proba = model.predict_proba(new_customer_df)
    
    # Display result
    churn_probability = prediction_proba[0][1]
    
    print("\n" + "="*30)
    print("--- PREDICTION RESULTS ---")
    print("="*30)

    if prediction[0] == 1:
        print(f"Prediction: Customer WILL CHURN 😟")
    else:
        print(f"Prediction: Customer will NOT churn 😊")

    print(f"Confidence (Churn Probability): {churn_probability * 100:.2f}%")
    print("="*30 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting application.")