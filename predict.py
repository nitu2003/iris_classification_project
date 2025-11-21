import joblib
import numpy as np

def predict_iris(model_path, input_features):
    model = joblib.load(model_path)
    prediction = model.predict([input_features])
    return prediction[0]

if __name__ == "__main__":
    # Example input: [sepal_length, sepal_width, petal_length, petal_width]
    sample = [5.1, 3.5, 1.4, 0.2]

    species = predict_iris("decision_tree.pkl", sample)
    print("Predicted Species Class:", species)
