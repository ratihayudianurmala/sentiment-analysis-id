import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

# load data
df = pd.read_csv("data/raw.csv")
X = df["text"]
y = df["sentiment"]

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# setup MLflow
mlflow.set_experiment("sentiment-analysis")

with mlflow.start_run():
    # params
    max_features = 3000
    C = 0.5

    # log params
    mlflow.log_param("max_features", max_features)
    mlflow.log_param("C", C)
    mlflow.log_param("model", "LogisticRegression")

    # train
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(C=C, max_iter=1000)
    model.fit(X_train_vec, y_train)

    # evaluate
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label="positive")

    # log metrics
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    # log model
    mlflow.sklearn.log_model(model, "model")

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")
