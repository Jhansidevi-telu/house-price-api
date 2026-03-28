import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Dummy/simple dataset (safe fallback)
data = pd.DataFrame({
    "area": [800, 1000, 1200, 1500, 1800],
    "bedrooms": [2, 2, 3, 3, 4],
    "bathrooms": [1, 1, 2, 2, 3],
    "price": [120000, 150000, 200000, 250000, 300000]
})

X = data[["area", "bedrooms", "bathrooms"]]
y = data["price"]

model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved!")