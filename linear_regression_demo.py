import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

dataset_path = "BostonHousing.csv"
if not os.path.exists(dataset_path):
    print(f"Dataset '{dataset_path}' not found in the root folder.")
    exit()

data = pd.read_csv(dataset_path)


X = data.drop('MEDV', axis=1)  
y = data['MEDV']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)
print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='blue', label='Predicted vs Actual')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label='Ideal Fit')
plt.xlabel('Actual MEDV')
plt.ylabel('Predicted MEDV')
plt.title('Linear Regression: Actual vs Predicted MEDV')
plt.legend()
plt.grid(True)
plt.show()