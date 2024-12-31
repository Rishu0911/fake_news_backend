import pandas as pd
from joblib import load

from word_processor import wordopt
from sklearn.feature_extraction.text import TfidfVectorizer

LR = load('LR_trained_model.joblib')
DT = load('LR_trained_model.joblib')
RF = load('LR_trained_model.joblib')
vectorization = TfidfVectorizer()

def output_label(n):
    if n == 0:
        return 'Fake news'
    elif n == 1:
        return 'Not a Fake news'

def manual_testing(news):
    testing_news ={"text": [news]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test['text'] = new_def_test["text"].apply(wordopt)
    new_x_test = new_def_test["text"]
    new_xv_test = vectorization.transform(new_x_test)
    lr_pred = LR.predict(new_xv_test)
    dt_pred = DT.predict(new_xv_test)
    rf_pred = RF.predict(new_xv_test)
    print(output_label(lr_pred))
    print(output_label(dt_pred))
    print(output_label(rf_pred))

news=str(input())
manual_testing(news)