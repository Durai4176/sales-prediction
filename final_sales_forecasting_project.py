import streamlit as st 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import base64
import warnings
warnings.filterwarnings('ignore')

def set_background(image_file):
    with open(image_file, "rb") as image:
        encoded_string = base64.b64encode(image.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url(data:image/jpg;base64,{encoded_string});
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
set_background("c:/Users/kumar/OneDrive/Documents/streamlit/finalpp.jpg")

# Load the dataset
@st.cache_data
def load_data(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Feature Engineering Function
def create_features(df):
    df['Year'] = 2024  # Set the year (assuming we're predicting for 2024)
    df['Month'] = df['month_number']  # Use 'month_number' as the month feature
    df['WeekOfYear'] = 0  # No longer used, can be set to 0 or dropped

    # Create lag features for 'total_units' (adjust as necessary)
    for lag in range(1, 8):
        df[f'lag_{lag}'] = df['total_units'].shift(lag)
    
    # Drop rows with NaN values resulting from lag features
    df.dropna(inplace=True)
    return df

# Model Training Function
def train_model(df):
    try:
        X = df.drop(columns=['total_units'])
        y = df['total_units']

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Scaling the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Model building - Random Forest
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)

        # Predicting sales
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)

        # Evaluating the model
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

        return model, scaler, y_pred_test, test_rmse, X_test, y_test
    except Exception as e:
        st.error(f"Error during model training: {e}")
        return None, None, None, None, None, None

# Streamlit App
st.title("Monthly Sales Forecasting for Company Products 🛒📈")

# Step 1: Load Data
uploaded_file = st.file_uploader("Upload your sales data CSV file 📂", type="csv")
if uploaded_file is not None:
    df = load_data(uploaded_file)
    if df is not None:
        st.subheader("Sales Data Overview 👀")
        st.write(df)

        # Step 2: Show Sales Data Visualization 📊
        st.subheader("Sales Over Time ⏳")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df.index, df['total_units'], label='Total Units Sold', color='blue')
        ax.set_title('Sales Over Time')
        ax.set_xlabel('Index')
        ax.set_ylabel('Total Units')
        st.pyplot(fig)

        # Step 3: Feature Engineering
        df = create_features(df)
        st.write("Generated features for modeling (Year, Month, and lag features).")

        # Train the model
        if st.button("Train Model 🚀"):
            model, scaler, y_pred_test, test_rmse, X_test, y_test = train_model(df)

            if model is not None:
                # Show model performance
                st.subheader(f"Model Performance: Test RMSE = {test_rmse:.2f} 🏆")

                # Store the trained model and scaler for later use
                st.session_state.model = model
                st.session_state.scaler = scaler
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.y_pred_test = y_pred_test

        # Interactive forecast for user input after training
        st.subheader("Forecast Future Sales 🔮")
        # Use session state to retain input values
        if 'input_lag' not in st.session_state:
            st.session_state.input_lag = 0
        if 'input_month' not in st.session_state:
            st.session_state.input_month = 1
        # Unit Price input for profit calculation
        unit_price = st.number_input("Enter the unit price per item ($):", min_value=0.0, value=10.0)
        
        st.session_state.input_lag = st.number_input('Enter last month sales or totalunit (previous month):', min_value=0, value=st.session_state.input_lag)
        st.session_state.input_month = st.number_input('Enter Month (1-12):', min_value=1, max_value=12, value=st.session_state.input_month)

# In your 'Predict Sales 💡' button action, after predicting future sales:
if st.button("Predict Sales 💡"):
    # Ensure model and scaler are available
    if 'model' in st.session_state and 'scaler' in st.session_state:
        # Prepare future data based on user inputs
        future_data = pd.DataFrame({
            'Year': [2024],
            'Month': [st.session_state.input_month],  # Use the selected month
            'lag_1': [st.session_state.input_lag],
            'lag_2': [st.session_state.input_lag],
            'lag_3': [st.session_state.input_lag],
            'lag_4': [st.session_state.input_lag],
            'lag_5': [st.session_state.input_lag],
            'lag_6': [st.session_state.input_lag],
            'lag_7': [st.session_state.input_lag]
        })

        # Ensure future_data has the same columns as X used in training
        missing_cols = set(st.session_state.X_test.columns) - set(future_data.columns)
        for col in missing_cols:
            future_data[col] = 0

        # Ensure the correct order of columns
        future_data = future_data[st.session_state.X_test.columns]

        # Perform scaling and prediction
        try:
            future_scaled = st.session_state.scaler.transform(future_data)
            future_sales = st.session_state.model.predict(future_scaled)

            # Calculate future profit
            future_profit = future_sales[0] * unit_price
            st.write(f"Predicted sales (or unit) for the next month: {future_sales[0]:.2f} 💰")
            st.write(f"Predicted profit for the next month : ${future_profit:.2f} 💵")

            # Calculate actual and predicted profits for the past (test) data
            actual_profit = st.session_state.y_test * unit_price
            predicted_profit = st.session_state.y_pred_test * unit_price

            # Now display the actual vs predicted profit graph after prediction
            st.subheader("Actual vs Predicted Profit 📉")

            try:
                # Create a combined dataframe for plotting Actual vs Predicted Profit
                all_actual_profit = np.concatenate([actual_profit, [future_profit]])
                all_predicted_profit = np.concatenate([predicted_profit, [future_profit]])

                # Generate indices for plotting
                all_indices = np.arange(len(actual_profit) + 1)

                # Create the plot
                fig, ax = plt.subplots(figsize=(10, 6))

                # Plot actual profit (blue) and predicted profit (red dashed line)
                ax.plot(np.arange(len(actual_profit)), actual_profit, label='Actual Profit', color='blue', marker='o')
                ax.plot(np.arange(len(predicted_profit)), predicted_profit, label='Predicted Profit', color='red', linestyle='--', marker='x')

                # Plot the future predicted profit as a red point at the end of the series
                ax.plot(len(actual_profit), future_profit, 'ro', label='Predicted Future Profit')

                # Set the title, labels, and legend
                ax.set_title('Actual vs Predicted Profit')
                ax.set_xlabel('Index')
                ax.set_ylabel('Total Profit ($)')
                ax.legend()

                # Display the plot in Streamlit
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error plotting profit: {e}")

            # Calculate accuracy of past predicted profits
            mae = mean_absolute_error(actual_profit, predicted_profit)
            mse = mean_squared_error(actual_profit, predicted_profit)
            rmse = np.sqrt(mse)
         

            # Display accuracy metrics
            st.header(f"Accuracy Metrics for Model Prediction on Test Data:")

            # Mean Squared Error (MSE)
            st.write(f"<span style='color:#FFA500; font-size:30px;'>Mean Squared Error (MSE) 💢</span>: {mse:.2f}", unsafe_allow_html=True)
            st.write('---')

            # Mean Absolute Error (MAE)
            st.write(f"<span style='color:#FFA500; font-size:30px;'>Mean Absolute Error (MAE) 💢</span>: {mae:.2f}", unsafe_allow_html=True)
            st.write('---')

            # Correlation
            st.write(f"<span style='color:#FFA500; font-size:30px;'>Root Mean Squared Error💢</span>: {rmse:.2f}", unsafe_allow_html=True)
            st.write('---')


            # Correlation Analysis
            st.header("Correlation Analysis with Heatmap 📝",divider='red')
            
            st.write("<span style='color:#008000; font-size:30px;'>Correlation Analysis 📑</span>:", unsafe_allow_html=True)
            corr_matrix = df.corr()
            st.write(corr_matrix)

            # Plot correlation heatmap
            st.write("<span style='color:#008000; font-size:30px;'>Correlation Heatmap 🔥</span>:", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(10, 6))
            cax = ax.matshow(corr_matrix, cmap='coolwarm', alpha=0.8)
            fig.colorbar(cax)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Prediction error: {e}")
    else:
        st.error("Model is not trained yet.")
