import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Titanic Dataset.csv")
print(df.head(10))
print(df.info())

print(df.isnull().sum())

num_data = df.drop(["Name", "Ticket", "Cabin", "Embarked", "Gender"], axis=1)
labels = ["PassengerID", "Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]

for label in labels:
    plt.boxplot(num_data[labels])
    print(f"Distribution of {labels}")
    plt.show()

scaler = StandardScaler()
num_data = scaler.fit_transform(num_data)