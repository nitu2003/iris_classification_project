from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

def train_models(X_train,y_train):
    models={
        "Logistic Regression":LogisticRegression(max_iter=200),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree" : DecisionTreeClassifier()
    }

    trained = {}

    for name,model in models.items():
        model.fit(X_train,y_train)
        trained[name] = model

    return trained 

def evaluate_model(model,X_test,y_test):
    y_pred = model.predict(X_test)    
    acc = accuracy_score(y_test,y_pred)
    report = classification_report(y_test,y_pred)
    cm = confusion_matrix(y_test,y_pred)

    return acc,report,cm,y_pred