from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load Dataset
# -----------------------------
df = pd.read_csv('netflix_titles.csv')

# Drop unwanted columns
# -----------------------------
df = df.drop([
    'show_id',
    'title',
    'director',
    'cast',
    'description'
], axis=1)

# Fill null values
# -----------------------------
df['country'] = df['country'].fillna('Unknown')
df['rating'] = df['rating'].fillna(df['rating'].mode()[0])

# Remove duplicates
# -----------------------------
df = df.drop_duplicates()

# Create Encoders
# -----------------------------
country_encoder = LabelEncoder()
rating_encoder = LabelEncoder()
listed_encoder = LabelEncoder()

# Fit encoders
# -----------------------------
df['country_encoded'] = country_encoder.fit_transform(
    df['country'].astype(str)
)


df['rating_encoded'] = rating_encoder.fit_transform(
    df['rating'].astype(str)
)


df['listed_encoded'] = listed_encoder.fit_transform(
    df['listed_in'].astype(str)
)

# Create mappings for dropdowns
# -----------------------------
country_mapping = dict(
    zip(
        country_encoder.classes_,
        country_encoder.transform(country_encoder.classes_)
    )
)

rating_mapping = dict(
    zip(
        rating_encoder.classes_,
        rating_encoder.transform(rating_encoder.classes_)
    )
)

listed_mapping = dict(
    zip(
        listed_encoder.classes_,
        listed_encoder.transform(listed_encoder.classes_)
    )
)
years=sorted(df['release_year'].unique())

# Load trained model
# -----------------------------
years=sorted(df['release_year'].unique())
model = joblib.load('netflix_random_forest.pkl')


@app.route('/')
def home():

    return render_template(
        'index.html',
        countries=country_mapping,
        ratings=rating_mapping,
        categories=listed_mapping,
        years=years
    )


@app.route('/predict', methods=['POST'])
def predict():

    country = int(request.form['country'])

    release_year = int(request.form['release_year'])

    rating = int(request.form['rating'])

    listed_in = int(request.form['listed_in'])

    data = np.array([[
        country,
        release_year,
        rating,
        listed_in
    ]])

    prediction = model.predict(data)

    if prediction[0] == 0:

        result = 'Movie'

    else:

        result = 'TV Show'

    return render_template(
        'index.html',
        prediction_text=f'Prediction : {result}',
        countries=country_mapping,
        ratings=rating_mapping,
        categories=listed_mapping,
        years=years
    )


if __name__ == '__main__':

    app.run(debug=True)