from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from joblib import load
import numpy as np
from starlette.middleware.cors import CORSMiddleware
import pandas as pd

from word_processor import wordopt

# Initialize FastAPI app
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Allow only this domain
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)

# Load pre-trained models and vectorizer
vectorizer = load('vectorizer.joblib')  # Assuming you've saved the vectorizer
LR_model = load('LR_trained_model.joblib')
DT_model = load('DT_trained_model.joblib')
RF_model = load('RF_trained_model.joblib')


# Define a request model using Pydantic
class NewsItem(BaseModel):
    text: str


# Function to predict the class of a news article
def predict_news_article(text: str):
    # Vectorize the text input
    testing_news = {"text": [text]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test['text'] = new_def_test["text"].apply(wordopt)
    new_x_test = new_def_test["text"]
    text_vectorized = vectorizer.transform(new_x_test)

    # Predictions from each model
    lr_pred = LR_model.predict(text_vectorized)
    dt_pred = DT_model.predict(text_vectorized)
    rf_pred = RF_model.predict(text_vectorized)

    # Return the majority vote (simple majority rule)
    pred_class = np.round(np.mean([lr_pred[0], dt_pred[0], rf_pred[0]]))  # Majority vote

    # Map the prediction to human-readable output
    prediction = "Fake" if pred_class == 0 else "Real"

    return prediction


# Define a POST endpoint to receive news article text for classification
@app.post("/predict/")
def predict(news_item: NewsItem):
    try:
        # Extract the text from the request
        text = news_item.text

        # Validate if text is provided
        if not text:
            raise HTTPException(status_code=400, detail="No text provided")

        # Get prediction from the model
        prediction = predict_news_article(text)

        # Return the prediction
        return {"prediction": prediction}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))