from flask import Flask, render_template, request
import os
import joblib

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models", "spam_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    message = ""

    if request.method == "POST":
        message = request.form.get("message", "").strip()

        if message:
            transformed_message = vectorizer.transform([message])
            result = model.predict(transformed_message)[0]

            prediction = str(result).upper()

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(transformed_message)[0]
                confidence = round(float(max(probabilities)) * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        message=message
    )

if __name__ == "__main__":
    app.run()
