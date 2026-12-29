from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def run_model():
    # 1. Load dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    # 2. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 4. Build & train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 5. Predict & evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    return f"""
    <html>
      <head>
        <title>ML Lab 7 - Logistic Regression</title>
        <style>
          body {{ font-family: Arial, sans-serif; padding: 30px; background: #0f172a; color: #f1f5f9; }}
          pre {{ background: #1e293b; padding: 15px; border-radius: 8px; overflow-x: auto; }}
          h2 {{ color: #38bdf8; }}
        </style>
      </head>
      <body>
        <h2>Logistic Regression Output (Breast Cancer Dataset)</h2>
        <p><b>Accuracy:</b> {acc:.4f} ({acc*100:.2f}%)</p>
        <h3>Confusion Matrix:</h3>
        <pre>{cm}</pre>
        <h3>Classification Report:</h3>
        <pre>{report}</pre>
      </body>
    </html>
    """