import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv ("netflix_titles.csv")
df
print (df.info())
print (df.shape)
df.describe()
print (df.isnull().sum())
print(df.columns)
df =df.drop ([
    'show_id',
    'title',
    'director',
    'cast',
    'description'
],axis=1)
df.head(1)
df['country'].isnull().sum()
df['type'].isnull().sum()
df['date_added'].isnull().sum()
df['release_year'].isnull().sum()
df['duration'].isnull().sum()
df['listed_in'].isnull().sum()
df['country'] =df['country'].fillna('Unknown') 
df['country'].isnull().sum()
df['rating'] =df['rating'].fillna(df['rating'].mode()[0]
                                 )
print(df.duplicated().sum())
df = df.drop_duplicates()
sns.countplot(x='type',data=df)
plt.title('Movies vs TV shows')
plt.show()
plt.figure(figsize=(10,5))
sns.countplot(y='rating',data=df)
plt.show()
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()

categorical_columns = [
    'type',
    'country',
    'rating',
    'listed_in'
]

for col in categorical_columns:

    df[col] = encoder.fit_transform(
        df[col].astype(str)
    )
dfx=df.drop('type',axis=1)
dfy=df['type']
dfx
dfx = dfx.drop([
    'date_added',
    'duration'
], axis=1)
dfx=dfx.apply(pd.to_numeric)
print(dfx.dtypes)
dfy=dfy.astype(int)
from sklearn.model_selection import train_test_split
x_train,x_test, y_train, y_test = train_test_split(
    dfx,
    dfy,
    test_size=0.2,
    random_state=42
)
from sklearn.preprocessing import StandardScaler
scaler= StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
print (dfx.dtypes)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(

    n_estimators=200,

    random_state=42
)

model.fit(x_train, y_train)
predictions= model.predict (x_test)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(
    y_test,
    predictions
)

print(accuracy)
from sklearn.metrics import classification_report
print(
    classification_report(
        y_test,
        predictions
    )
)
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

plt.show()
importance= model.feature_importances_
feature_names = dfx.columns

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
import joblib

joblib.dump(model, 'netflix_random_forest.pkl')

print("Model Saved Successfully")
print(df[['country', 'rating', 'listed_in']].head(30))



