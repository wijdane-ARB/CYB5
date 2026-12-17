"""URL features v2 (ADDITIVE). v1 (url_features.py) is untouched so Exp42 stays reproducible.
v2 = the 26 v1 features + 4 new families (lexical, impersonation, structure, randomness).
Pure string parsing: never opens a link."""
from __future__ import annotations

import re
from functools import lru_cache
from urllib.parse import urlsplit

import numpy as np

from url_features import (
    FEATURE_FAMILIES as V1_FAMILIES, FEATURE_NAMES as V1_NAMES, IP_RE,
    _entropy, extract_urls, message_features, reverse_defang,
)

SUSPICIOUS_WORDS = (
    "login", "signin", "sign-in", "verify", "verification", "secure", "account", "update",
    "confirm", "password", "passwd", "billing", "invoice", "suspend", "unlock", "wallet",
    "authenticate", "webscr", "alert", "validate", "recover", "security",
)
BRANDS = (
    "paypal", "apple", "microsoft", "office365", "outlook", "amazon", "google", "gmail",
    "facebook", "instagram", "netflix", "dhl", "fedex", "usps", "dropbox", "docusign",
    "linkedin", "whatsapp", "bankofamerica", "wellsfargo", "chase", "citibank", "hsbc",
    "santander", "bbva", "binance", "coinbase", "attijariwafa", "orange",
)
# Registered-domain labels that legitimately belong to a brand (small, extend for your data).
BRAND_OWNED = {"live", "office", "microsoftonline", "amazonaws", "googleapis", "gstatic",
               "googleusercontent", "fbcdn", "windows", "apple", "icloud", "youtube"}
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}
EXEC_EXT = (".exe", ".scr", ".zip", ".rar", ".js", ".apk", ".jar", ".msi", ".bat", ".vbs", ".iso")
WEB_EXT = (".php", ".html", ".htm", ".asp", ".aspx", ".cgi")
ANCHOR_RE = re.compile(r"""(?is)<a\s[^>]*?href\s*=\s*["']([^"']+)["'][^>]*>(.*?)</a>""")
DOMAIN_IN_TEXT = re.compile(r"(?i)(?:https?://)?((?:[a-z0-9-]+\.)+[a-z]{2,})")
EMBEDDED_RE = re.compile(r"(?i)(https?(?::|%3a)(?:/|%2f)(?:/|%2f))")

NEW_FAMILIES = {
    "lexical": ["susp_words_max", "any_susp_in_host", "any_susp_in_path"],
    "impersonation": ["any_brand_impersonation", "n_brand_hits_max", "n_anchor_mismatch"],
    "structure": ["path_depth_max", "n_params_max", "any_embedded_url", "any_exec_ext",
                  "any_web_ext", "upper_ratio_max", "any_ip_obfuscated"],
    "randomness": ["name_len_max", "name_entropy_max", "name_vowel_ratio_min",
                   "name_consonant_run_max", "name_digit_letter_trans_max", "tld_len_max"],
}
FEATURE_FAMILIES_V2 = {**V1_FAMILIES, **NEW_FAMILIES}
FEATURE_NAMES_V2 = [n for names in FEATURE_FAMILIES_V2.values() for n in names]
NEW_NAMES = [n for names in NEW_FAMILIES.values() for n in names]


def _split_host(url: str):
    cand = "http://" + url if url.lower().startswith("www.") else url
    try:
        s = urlsplit(cand)
        return (s.hostname or "").lower(), s.path or "", s.query or ""
    except ValueError:
        return "", "", ""


def _reg_parts(labels: list[str]) -> tuple[str, str]:
    """Heuristic registered domain: (name, public suffix). Replace by tldextract if you can."""
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in SECOND_LEVEL:
        return labels[-3], labels[-2] + "." + labels[-1]
    if len(labels) >= 2:
        return labels[-2], labels[-1]
    return (labels[0] if labels else ""), ""


def _reg_domain(host: str) -> str:
    n, s = _reg_parts([x for x in host.split(".") if x])
    return f"{n}.{s}" if s else n


def _one_v2(url: str) -> dict:
    host, path, query = _split_host(url)
    labels = [x for x in host.split(".") if x]
    is_ip = bool(IP_RE.match(host)) or ":" in host
    ip_obf = (host.isdigit() and len(host) >= 8) or host.startswith("0x")
    name, suffix = ("", "") if (is_ip or ip_obf) else _reg_parts(labels)
    full = f"{host}{path}?{query}".lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", full) if t]
    hits = {b for b in BRANDS if any(t == b or (len(b) >= 5 and b in t) for t in tokens)}
    impersonation = bool(hits) and name not in hits and name not in BRAND_OWNED
    vowels = sum(c in "aeiou" for c in name)
    runs = re.findall(r"[^aeiou0-9\W_]+", name)
    trans = sum(1 for a, b in zip(name, name[1:]) if a.isdigit() != b.isdigit() and (a.isalnum() and b.isalnum()))
    pq = path + ("?" + query if query else "")
    segs = [x for x in path.split("/") if x]
    return {
        "susp": sum(w in full for w in SUSPICIOUS_WORDS),
        "susp_host": any(w in host for w in SUSPICIOUS_WORDS),
        "susp_path": any(w in (path + query).lower() for w in SUSPICIOUS_WORDS),
        "imp": impersonation, "hits": len(hits),
        "depth": len(segs), "params": (query.count("&") + 1) if query else 0,
        "embedded": bool(EMBEDDED_RE.search(pq)) or "//" in path,
        "exec": path.lower().endswith(EXEC_EXT), "web": path.lower().endswith(WEB_EXT),
        "upper": sum(c.isupper() for c in pq) / max(len(pq), 1),
        "ip_obf": ip_obf,
        "name_len": len(name), "name_ent": _entropy(name),
        "vowel": vowels / len(name) if name else 0.0,
        "crun": max((len(r) for r in runs), default=0), "trans": trans, "tld_len": len(suffix.split(".")[-1]) if suffix else 0,
    }


def anchor_mismatch(text) -> int:
    """HTML <a href=A>text-that-looks-like-domain-B</a> with different registered domains."""
    n = 0
    for href, label in ANCHOR_RE.findall(reverse_defang("" if text is None else str(text))):
        shown = DOMAIN_IN_TEXT.search(re.sub(r"<[^>]+>", "", label))
        if shown and _reg_domain(_split_host(href)[0]) not in ("", _reg_domain(shown.group(1).lower())):
            n += 1
    return n


def message_features_v2(text) -> list[float]:
    base, n_urls = message_features(text)          # v1 vector, unchanged (first 26 values)
    f = dict.fromkeys(NEW_NAMES, 0.0)
    f["n_anchor_mismatch"] = float(anchor_mismatch(text))
    urls = extract_urls(text)
    if urls:
        r = [_one_v2(u) for u in urls]
        mx = lambda k: float(max(x[k] for x in r))
        f.update(
            susp_words_max=mx("susp"), any_susp_in_host=mx("susp_host"), any_susp_in_path=mx("susp_path"),
            any_brand_impersonation=mx("imp"), n_brand_hits_max=mx("hits"),
            path_depth_max=mx("depth"), n_params_max=mx("params"), any_embedded_url=mx("embedded"),
            any_exec_ext=mx("exec"), any_web_ext=mx("web"), upper_ratio_max=mx("upper"),
            any_ip_obfuscated=mx("ip_obf"),
            name_len_max=mx("name_len"), name_entropy_max=mx("name_ent"),
            name_vowel_ratio_min=float(min(x["vowel"] for x in r)),
            name_consonant_run_max=mx("crun"), name_digit_letter_trans_max=mx("trans"),
            tld_len_max=mx("tld_len"),
        )
    return list(base) + [f[n] for n in NEW_NAMES]


@lru_cache(maxsize=None)
def _cached_features(text: str) -> tuple:
    """Each distinct email is parsed ONCE per process (cross-validation, several models and
    several seeds all re-featurize the same texts). Keys are the same str objects as the data."""
    return tuple(message_features_v2(text))


def clear_feature_cache() -> None:
    _cached_features.cache_clear()


def featurize_v2(texts) -> np.ndarray:
    rows = [_cached_features("" if t is None else str(t)) for t in texts]
    return np.asarray(rows, dtype=float).reshape(-1, len(FEATURE_NAMES_V2))
