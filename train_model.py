import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("netflix_titles.csv")

print(df.info())
print(df.shape)
print(df.isnull().sum())

# Drop unwanted columns
df = df.drop([
    'show_id',
    'title',
    'director',
    'cast',
    'description'
], axis=1)

# Fill missing values
df['country'] = df['country'].fillna('Unknown')

df['rating'] = df['rating'].fillna(
    df['rating'].mode()[0]
)

df['date_added'] = df['date_added'].fillna('Unknown')

df['duration'] = df['duration'].fillna('Unknown')

# Remove duplicates
print(df.duplicated().sum())
df = df.drop_duplicates()

# -----------------------------
# Visualization
# -----------------------------

sns.countplot(x='type', data=df)
plt.title('Movies vs TV Shows')
plt.show()

plt.figure(figsize=(10,5))
sns.countplot(y='rating', data=df)
plt.show()

# -----------------------------
# Label Encoding
# -----------------------------

from sklearn.preprocessing import LabelEncoder

type_encoder = LabelEncoder()
country_encoder = LabelEncoder()
rating_encoder = LabelEncoder()
listed_encoder = LabelEncoder()

df['type'] = type_encoder.fit_transform(
    df['type']
)

df['country'] = country_encoder.fit_transform(
    df['country'].astype(str)
)

df['rating'] = rating_encoder.fit_transform(
    df['rating'].astype(str)
)

df['listed_in'] = listed_encoder.fit_transform(
    df['listed_in'].astype(str)
)

# -----------------------------
# Features & Target
# -----------------------------

x = df.drop('type', axis=1)

y = df['type']

# Drop unwanted columns
x = x.drop([
    'date_added',
    'duration'
], axis=1)

# Convert to numeric
x = x.apply(pd.to_numeric)

print(x.dtypes)

# -----------------------------
# Train Test Split
# -----------------------------

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Feature Scaling
# -----------------------------

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

x_test = scaler.transform(x_test)

# -----------------------------
# Random Forest Model
# -----------------------------

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced'
)

model.fit(x_train, y_train)

# -----------------------------
# Prediction
# -----------------------------

predictions = model.predict(x_test)

# -----------------------------
# Accuracy
# -----------------------------

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy :", accuracy)

# -----------------------------
# Classification Report
# -----------------------------

from sklearn.metrics import classification_report

print(
    classification_report(
        y_test,
        predictions
    )
)

# -----------------------------
# Confusion Matrix
# -----------------------------

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    y_test,
    predictions
)

sns.heatmap(
    cm,
    annot=True,
    fmt='d'
)

plt.title("Confusion Matrix")
plt.show()

# -----------------------------
# Feature Importance
# -----------------------------

importance = model.feature_importances_

feature_names = x.columns

importance_df = pd.DataFrame({

    'Feature': feature_names,

    'Importance': importance
})

print(
    importance_df.sort_values(
        by='Importance',
        ascending=False
    )
)

# -----------------------------
# Save Model
# -----------------------------

import joblib

joblib.dump(
    model,
    'netflix_random_forest.pkl'
)

print("Model Saved Successfully")

# -----------------------------
# Show Encoded Values
# -----------------------------

print("\nCountry Encoding:")
print(
    dict(
        zip(
            country_encoder.classes_,
            country_encoder.transform(
                country_encoder.classes_
            )
        )
    )
)

print("\nRating Encoding:")
print(
    dict(
        zip(
            rating_encoder.classes_,
            rating_encoder.transform(
                rating_encoder.classes_
            )
        )
    )
)

print("\nCategory Encoding:")
print(
    dict(
        zip(
            listed_encoder.classes_,
            listed_encoder.transform(
                listed_encoder.classes_
            )
        )
    )
)