import joblib
import numpy as np 

def load_model(path='models/iris_model.joblib'):
    return joblib.load(path)

def predict(features):
    """features: список/массив из 4 чисел: SepalLength, SepalWidth, PetalLength, PetalWidth"""
    model = load_model()
    prediction = model.predict([features])[0]
    return prediction

if __name__ == '__main__':
    sample_features = []
    pred = predict(sample_features)
    print(f"Предсказанный вид - {pred}")
