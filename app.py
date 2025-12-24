import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Title
st.title("House Price Predictor")

# Input Data
st.write("Enter house details to predict the price:")

size = st.number_input("Size in sq ft", min_value=100, max_value=5000, value=900)

# Example Dataset
data = pd.DataFrame({
    'Size': [500, 700, 1000, 1200],
    'Price': [50000000, 70000000, 100000000, 120000000]
})

# Train Model
X = data[['Size']]
y = data['Price']
model = LinearRegression()
model.fit(X, y)

# Make Prediction
predicted_price = model.predict([[size]])
st.success(f"Predicted price: UGX {predicted_price[0]:,.0f}")

# Show Data
st.write("Example Dataset")
st.write(data)

# Plot
plt.scatter(data['Size'], data['Price'])
plt.plot(data['Size'], model.predict(X), color='red')
plt.xlabel("Size (sq ft)")
plt.ylabel("Price (UGX)")
st.pyplot(plt)
