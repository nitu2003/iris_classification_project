import matplotlib.pyplot as plt 
import seaborn as sns 
from src.preprocess import load_iris_dataset,preprocess_data,split_data
from src.models import train_models,evaluate_model


def main():
    print("📌 Loading Iris Dataset...")
    df = load_iris_dataset()

    print("📌 Preprocessing...")
    X,y ,encoder = preprocess_data(df)

    print("📌 Splitting data...")
    X_train,X_test,y_train,y_test = split_data(X,y)

    print("📌 Tranning Logistic Regression , KNN <Decision Tree ...")
    trained = train_models(X_train,y_train)

    accuracies = {}

    print("\n📊 Model Result\n")
    for name,model in trained.items():
        acc,report,cm,_ = evaluate_model(model,X_test,y_test)
        accuracies[name] = acc

        print(f"\n===== {name} =====")
        print("Accuracy:", acc)
        print(report)

        # save confusion matrix plot
        plt.figure(figsize=(4,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"{name} - Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.savefig(f"{name.lower().replace(' ', '_')}_cm.png")
        plt.close()

    # Accuracy comparison plot
    plt.figure(figsize=(6, 4))
    plt.bar(accuracies.keys(), accuracies.values())
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.savefig("model_accuracies.png")
    plt.close()

    print("\n✅ All models trained! Confusion matrices and accuracy plot saved.")

if __name__ == "__main__":
    main()


