import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("hypertension_dataset.csv")  # You already did this
print(df.head())  # View first 5 rows

df_clean = df.copy()

# Convert target column (Yes/No → 1/0)
df_clean['Has_Hypertension'] = df_clean['Has_Hypertension'].map({'Yes': 1, 'No': 0})

# Encode all other text columns
categorical_cols = df_clean.select_dtypes(include='object').columns

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col])
    label_encoders[col] = le

print(df_clean.head())  # Now all data is numeric

from sklearn.model_selection import train_test_split

X = df_clean.drop("Has_Hypertension", axis=1)  # features
y = df_clean["Has_Hypertension"]               # target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

import pickle

with open("model.pkl", "wb") as f:
    pickle.dump((model, label_encoders), f)
