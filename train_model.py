import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from word_processor import wordopt


def train():
    print("inside training")
    true_df = pd.read_csv("D:\\shubham\\ML\\fake-news\\dataset\\True.csv")
    fake_df = pd.read_csv("D:\\shubham\\ML\\fake-news\\dataset\\Fake.csv")
    fake_df['class'] = 0
    true_df['class'] = 1

    fake_manual_testing_df = true_df.tail(10)
    for i in range(21480, 21470, -1):
        fake_df.drop([i], axis=0, inplace=True)

    true_manual_testing_df = true_df.tail(10)
    for i in range(21416, 21406, -1):
        true_df.drop([i], axis=0, inplace=True)

    fake_manual_testing_df['class'] = 0
    true_manual_testing_df['class'] = 1

    merge_df = pd.concat([fake_df, true_df], axis=0)

    df = merge_df.drop(['title', 'subject', 'date'], axis=1)

    data = df.sample(frac=1)

    data.reset_index(inplace=True)
    data.drop(['index'], axis=1, inplace=True)

    data['text'] = data['text'].apply(wordopt)
    x = data['text']
    y = data['class']

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

    vectorization = TfidfVectorizer()
    xv_train = vectorization.fit_transform(x_train)
    xv_test = vectorization.transform(x_test)
    dump(vectorization,'vectorizer.joblib')

    LR = LogisticRegression()
    LR.fit(xv_train, y_train)

    dump(LR, 'LR_trained_model.joblib')

    pred_lr = LR.predict(xv_test)
    LR.score(xv_test, y_test)
    print(classification_report(y_test, pred_lr))

    DT = DecisionTreeClassifier()
    DT.fit(xv_train, y_train)

    dump(DT, 'DT_trained_model.joblib')

    pred_dt = DT.predict(xv_test)
    DT.score(xv_test, y_test)
    print(classification_report(y_test, pred_dt))


    from sklearn.ensemble import RandomForestClassifier

    RF = RandomForestClassifier()
    RF.fit(xv_train, y_train)

    dump(RF, 'RF_trained_model.joblib')

    pred_rf = RF.predict(xv_test)
    RF.score(xv_test, y_test)
    print(classification_report(y_test, pred_rf))

train()