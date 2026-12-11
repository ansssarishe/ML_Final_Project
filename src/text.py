# the listing description as a feature (notebook 05)
#
# The card has only 15 keyword flags from the description. Here the whole text is used: TF-IDF of character
# 3-5-grams (handles Russian word endings: "ремонт", "ремонтом", "евроремонт") and a Ridge regression that
# predicts log(price) from the text alone. Its prediction, `text_price`, becomes one extra feature for XGBoost
# (stacking).
#
# No leakage: a listing's `text_price` must come from a text model that did not see its building. So inside any
# training set it is computed out-of-fold (GroupKFold by building), and rows outside the training set get the
# text model fitted on the whole training set.
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

TEXT = "description"
TEXT_FEATURE = "text_price"
ALPHA = 3.0          # Ridge strength (notebook 05: alpha 1 is slightly better for the text alone; not re-tuned)


def text_model(alpha=ALPHA, analyzer="char_wb"):
    if analyzer == "word":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000,
                              sublinear_tf=True)
    return make_pipeline(vec, Ridge(alpha=alpha))


def texts(df):
    return df[TEXT].fillna("").astype(str)


def text_feature(train, y, others=(), k=5, alpha=ALPHA):
    """Out-of-fold text_price for `train` (grouped by building), and text_price for every frame in `others`
    from a text model fitted on all of `train`. Returns (oof, [preds for others], fitted text model)."""
    oof = np.zeros(len(train))
    for a, b in GroupKFold(n_splits=k).split(train, groups=train["building"]):
        oof[b] = text_model(alpha).fit(texts(train.iloc[a]), y[a]).predict(texts(train.iloc[b]))
    final = text_model(alpha).fit(texts(train), y)
    return oof, [final.predict(texts(o)) for o in others], final


def with_text(train, y, others=(), alpha=ALPHA):
    """Copies of the frames with the text_price column added (see text_feature)."""
    oof, preds, final = text_feature(train, y, others, alpha=alpha)
    return [train.assign(**{TEXT_FEATURE: oof})] + [o.assign(**{TEXT_FEATURE: p}) for o, p in zip(others, preds)], final


def oof_predict_text(make_pipe, cols, df, y, splits, alpha=ALPHA):
    """Like utils.oof_predict, but text_price is rebuilt inside every fold (nested), so the held-out fold never
    influences its own text feature. `cols` must contain TEXT_FEATURE."""
    pred = np.zeros(len(y))
    for tr, va in splits:
        (a, b), _ = with_text(df.iloc[tr], y[tr], [df.iloc[va]], alpha)
        pred[va] = make_pipe().fit(a[cols], y[tr]).predict(b[cols])
    return pred
