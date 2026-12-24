# the listing description as one feature for XGBoost (tested in notebook 05)
# TF-IDF + Ridge predict log(price) only from the text, and this prediction becomes the feature text_price
# important: text_price of a training listing has to come from a text model that did not see its building,
# otherwise the price would leak into the feature
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline


def text_model(alpha=3.0, analyzer="char_wb"):
    if analyzer == "word":
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    else:
        # parts of words (3-5 letters), so "ремонт" and "евроремонт" are similar
        tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000,
                                sublinear_tf=True)
    return make_pipeline(tfidf, Ridge(alpha=alpha))


def texts(df):
    return df["description"].fillna("").astype(str)


def add_text_price(train, other):
    # returns both tables with the text_price column, and the text model trained on all of train
    y = train["log_price"].to_numpy()
    train, other = train.copy(), other.copy()

    text_price = np.zeros(len(train))
    for a, b in GroupKFold(n_splits=5).split(train, groups=train["building"]):
        model = text_model().fit(texts(train.iloc[a]), y[a])
        text_price[b] = model.predict(texts(train.iloc[b]))
    train["text_price"] = text_price

    model = text_model().fit(texts(train), y)
    other["text_price"] = model.predict(texts(other))
    return train, other, model


def oof_predict_text(make_model, cols, df, splits):
    # the same as oof_predict in utils, but text_price is calculated again inside every fold
    pred = np.zeros(len(df))
    for a, b in splits:
        train, val, _ = add_text_price(df.iloc[a], df.iloc[b])
        pred[b] = make_model().fit(train[cols], train["log_price"]).predict(val[cols])
    return pred
