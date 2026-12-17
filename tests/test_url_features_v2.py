import io, pickle, random, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models")); sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from url_features import FEATURE_NAMES, message_features
from url_features_v2 import FEATURE_NAMES_V2, featurize_v2, message_features_v2
from url_models_v2 import make_model_v2
from fusion_v2 import FusionModel

I = FEATURE_NAMES_V2.index


def test_v1_is_a_prefix_of_v2():                       # regression: baseline features unchanged
    t = "Verify at http://192.168.1.1/login and www.bit.ly/x"
    assert message_features_v2(t)[:len(FEATURE_NAMES)] == message_features(t)[0]
    assert FEATURE_NAMES_V2[:len(FEATURE_NAMES)] == FEATURE_NAMES


def test_no_url_all_zero():
    assert all(x == 0 for x in message_features_v2("hello no link"))


def test_brand_impersonation():
    assert message_features_v2("http://paypal.secure-login.xyz/verify")[I("any_brand_impersonation")] == 1
    assert message_features_v2("http://paypal-secure.com/x")[I("any_brand_impersonation")] == 1
    assert message_features_v2("https://www.paypal.com/signin")[I("any_brand_impersonation")] == 0
    assert message_features_v2("https://accounts.google.com/x")[I("any_brand_impersonation")] == 0


def test_obfuscated_ip_embedded_url_ext():
    assert message_features_v2("http://3232235777/a")[I("any_ip_obfuscated")] == 1
    assert message_features_v2("http://a.com/r?u=http://evil.com")[I("any_embedded_url")] == 1
    assert message_features_v2("http://a.com/invoice.exe")[I("any_exec_ext")] == 1


def test_anchor_mismatch():
    html = '<a href="http://evil.example.net/x">www.mybank.com/login</a>'
    assert message_features_v2(html)[I("n_anchor_mismatch")] == 1
    ok = '<a href="http://www.mybank.com/x">www.mybank.com</a>'
    assert message_features_v2(ok)[I("n_anchor_mismatch")] == 0


def test_defang_is_reversed_by_extractor():            # replaces the stale v1 test
    from experiment38_distilbert_pilot import url_defang
    t = "Please go to https://secure-bank.example.com/login now."
    assert message_features(url_defang(t))[1] == 1


# ---- toy data (no private data needed): checks the plumbing, NOT real-world performance ----
def _toy(n=240, seed=0):
    r = random.Random(seed); X, y = [], []
    words = "meeting report team lunch project schedule update invoice password account".split()
    for i in range(n):
        phish = i % 2 == 0
        body = " ".join(r.choices(words, k=12)) + (" urgent verify now" if phish and r.random() < .7 else "")
        if r.random() < .75:
            if phish:
                u = r.choice([f"http://{r.choice(['paypal','apple','amazon'])}.secure-login{r.randint(1,99)}.{r.choice(['xyz','top','tk'])}/verify?id={r.randint(1,9999)}",
                              f"http://192.168.{r.randint(0,9)}.{r.randint(1,200)}/login.php", "http://bit.ly/a" + str(r.randint(1, 99))])
            else:
                u = r.choice(["https://www.github.com/org/repo", "https://docs.python.org/3/library", f"https://www.company{r.randint(1,9)}.com/news"])
            body += " " + u
        X.append(body); y.append(int(phish))
    return X, np.array(y)


def test_models_fit_predict_pickle():
    X, y = _toy()
    for kind in ("lr_ngram", "hgb", "ens"):
        m = make_model_v2(kind).fit(X[:160], y[:160])
        p = m.predict_proba(X[160:])[:, 1]
        assert p.shape == (80,) and ((p >= 0) & (p <= 1)).all()
        m2 = pickle.loads(pickle.dumps(m))
        assert np.allclose(m2.predict_proba(X[160:])[:, 1], p)


def test_fusion_handles_mail_without_url():
    X, y = _toy()
    f = FusionModel(url_kind="hgb", n_splits=3).fit(X[:180], y[:180])
    p = f.predict_proba(["urgent verify now meeting report", "lunch schedule team project"])[:, 1]
    assert p.shape == (2,) and np.isfinite(p).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)
