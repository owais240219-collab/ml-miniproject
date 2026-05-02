
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===============================
# 2. Load Dataset
# ===============================
data = pd.read_csv("retail_sales.csv")

print("\n--- Dataset Preview ---")
print(data.head())

print("\n--- Dataset Info ---")
print(data.info())

# ===============================
# 3. Data Preprocessing
# ===============================

# Convert Date column to datetime
data['Date'] = pd.to_datetime(data['Date'])

# Extract useful features
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Day'] = data['Date'].dt.day

# ===============================
# 4. Create Daily Revenue Dataset
# ===============================

daily_sales = data.groupby('Date').agg({
    'Total Amount': 'sum',
    'Quantity': 'sum'
}).reset_index()

daily_sales.rename(columns={'Total Amount': 'Revenue'}, inplace=True)

print("\n--- Daily Sales Preview ---")
print(daily_sales.head())

# ===============================
# 5. Feature Engineering
# ===============================

daily_sales['Day'] = daily_sales['Date'].dt.day
daily_sales['Month'] = daily_sales['Date'].dt.month

# ===============================
# 6. Exploratory Data Analysis
# ===============================

# Revenue Distribution
plt.figure()
sns.histplot(daily_sales['Revenue'], kde=True)
plt.title("Daily Revenue Distribution")
plt.show()

# Revenue over time
plt.figure()
plt.plot(daily_sales['Date'], daily_sales['Revenue'])
plt.title("Revenue Over Time")
plt.xticks(rotation=45)
plt.show()

# Correlation Heatmap
plt.figure()
sns.heatmap(daily_sales.corr(), annot=True)
plt.title("Correlation Matrix")
plt.show()

# ===============================
# 7. Feature Selection
# ===============================

X = daily_sales[['Quantity', 'Day', 'Month']]
y = daily_sales['Revenue']

# ===============================
# 8. Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 9. Model Training
# ===============================
model = LinearRegression()
model.fit(X_train, y_train)

print("\n--- Model Details ---")
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# ===============================
# 10. Prediction
# ===============================
y_pred = model.predict(X_test)

# ===============================
# 11. Evaluation
# ===============================
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Model Performance ---")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Actual vs Predicted Revenue")
plt.show()

residuals = y_test - y_pred
plt.figure()
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.show()

sample = np.array([[50, 15, 6]])  # Quantity, Day, Month
prediction = model.predict(sample)

print("\n--- Sample Prediction ---")
print("Predicted Revenue:", prediction[0])
