import pandas as pd 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score
import joblib
import os 
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db") 

# Загрузка данных
data = pd.read_csv('Iris.csv')
X = data.drop(['Id', 'Species'], axis=1)
y = data['Species']


# Сплит

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
    )


# Обучение

model = RandomForestClassifier (
    n_estimators=100, 
    max_depth=5, 
    random_state=42
)


# Прогноз, оценка и логирование MLflow

#mlflow.set_tracking_uri("http://127.0.0.1:5000")
with mlflow.start_run():

    mlflow.log_params(model.get_params())

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    mlflow.log_metrics({
    "accuracy": accuracy,
    "recall": recall,
    "f1": f1
    })


    # Сохранение модели 

    joblib.dump(model, 'models/iris_model.joblib')
