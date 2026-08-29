import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = {
    "temperature" : [15, 20, 25, 30, 35, 40],
    "electricity": [100, 140, 210, 320, 500, 750]
}

df = pd.DataFrame(data)

x = df[["temperature"]]
y = df["electricity"]

poly_features = PolynomialFeatures(degree=2, include_bias=False)
x_poly = poly_features.fit_transform(x)

model = LinearRegression()
model.fit(x_poly, y)

plt.scatter(x, y, color="blue", label="Data points")

x_range = np.linspace(x["temperature"].min(), x["temperature"].max(), 100).reshape(-1, 1) 
x_range_ply = poly_features.transform(x_range)
y_pred = model.predict(x_range_ply)

plt.plot(x_range, y_pred, color="red", label="منحنی شده")

plt.xlabel("temperature")
plt.ylabel("electricity")
plt.title("polynomial regrssion")
plt.legend()
plt.show()

print("مدل آموزش دید")
print(f"ضرب دما:{model.coef_[0]:.2f}")
print(f"ضرب دما^2:{model.coef_[1]:.2f}")
print(f"مقدار ثابت:{model.intercept_:.2f}")

