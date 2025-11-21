import pandas as pd 
from  sklearn.model_selection  import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_iris_dataset(path="data/iris.csv"):
    df = pd.read_csv(path)
    return df 

def preprocess_data(df):
    df = df.copy()

    #Encoded target column 
    le = LabelEncoder()
    df["species"] = le.fit_transform(df["species"])

    X= df.drop(columns=["species"])
    y = df["species"]

    return X,y,le

def split_data(X,y,test_size=0.2,random_state=42):
        return train_test_split(X,y,test_size=test_size,random_state = random_state)

