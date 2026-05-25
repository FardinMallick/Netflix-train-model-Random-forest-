from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv("netflix_titles.csv")

# Fill missing values
df['country'] = df['country'].fillna('Unknown')

df['rating'] = df['rating'].fillna(
    df['rating'].mode()[0]
)

df['listed_in'] = df['listed_in'].fillna('Unknown')

# -----------------------------
# LABEL ENCODING
# -----------------------------

country_encoder = LabelEncoder()
rating_encoder = LabelEncoder()
listed_encoder = LabelEncoder()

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
# DROPDOWN MAPPINGS
# -----------------------------

country_mapping = dict(
    zip(
        country_encoder.classes_,
        country_encoder.transform(
            country_encoder.classes_
        )
    )
)

rating_mapping = dict(
    zip(
        rating_encoder.classes_,
        rating_encoder.transform(
            rating_encoder.classes_
        )
    )
)

listed_mapping = dict(
    zip(
        listed_encoder.classes_,
        listed_encoder.transform(
            listed_encoder.classes_
        )
    )
)

# Release Years
years = sorted(df['release_year'].unique())

# -----------------------------
# LOAD MODEL
# -----------------------------

model = joblib.load(
    'netflix_random_forest.pkl'
)

# -----------------------------
# HOME PAGE
# -----------------------------

@app.route('/')

def home():

    return render_template(

        'index.html',

        countries=country_mapping,

        ratings=rating_mapping,

        categories=listed_mapping,

        years=years
    )

# -----------------------------
# PREDICT
# -----------------------------

@app.route('/predict', methods=['POST'])

def predict():

    country = int(
        request.form['country']
    )

    release_year = int(
        request.form['release_year']
    )

    rating = int(
        request.form['rating']
    )

    listed_in = int(
        request.form['listed_in']
    )

    data = np.array([[
        country,
        release_year,
        rating,
        listed_in
    ]])

    prediction = model.predict(data)

    if prediction[0] == 0:

        result = "Movie"

    else:

        result = "TV Show"

    return render_template(

        'index.html',

        prediction_text=f'Prediction : {result}',

        countries=country_mapping,

        ratings=rating_mapping,

        categories=listed_mapping,

        years=years,

        selected_country=country,

        selected_year=release_year,

        selected_rating=rating,

        selected_category=listed_in
    )

# -----------------------------
# RUN APP
# -----------------------------

if __name__ == '__main__':

    app.run(host="0.0.0.0",port=50000)