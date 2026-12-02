"""VoiceIQ engine: ingestion, sentiment, aspects, emotion, intent, routing, topics,
emerging-issue detection, root-cause investigation and action planning."""
import json
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd

# ============================================================== ingestion
def clean(df):
    df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].astype(str)
            if s.str.contains(r"\d").mean() > .8 and s.str.len().mean() < 30:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = pd.to_datetime(df[c], errors="coerce")
                if p.notna().mean() > .8:
                    df[c] = p
    return df.reset_index(drop=True)


def load_file(f):
    n = f.name.lower()
    if n.endswith((".xlsx", ".xls", ".xlsm", ".ods")):
        df = pd.read_excel(f)
    elif n.endswith(".json"):
        raw = json.load(f)
        if isinstance(raw, dict):
            raw = next((v for v in raw.values() if isinstance(v, list)), [raw])
        df = pd.json_normalize(raw)
    elif n.endswith(".parquet"):
        df = pd.read_parquet(f)
    elif n.endswith(".txt") and "," not in f.getvalue()[:2000].decode("utf-8", "ignore") and "\t" not in f.getvalue()[:2000].decode("utf-8", "ignore"):
        df = pd.DataFrame({"Review_Text": [l.strip() for l in f.getvalue().decode("utf-8", "ignore").splitlines() if l.strip()]})
    else:
        df = pd.read_csv(f, sep=None, engine="python")
    return clean(df)


def detect(df):
    m = {}
    txt = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    m["text"] = max(txt, key=lambda c: df[c].astype(str).str.len().mean()) if txt else None
    for k, pat in [("date", r"date|time|created|posted"), ("rating", r"rating|stars|score|csat"), ("product", r"product|item|sku|model"),
                   ("brand", r"brand|company|competitor|vendor"), ("channel", r"channel|source|platform|site"), ("region", r"region|country|city|location|state")]:
        m[k] = next((c for c in df.columns if re.search(pat, c, re.I) and c != m["text"]), None)
    if not m["date"]:
        m["date"] = next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None)
    if not m["rating"]:
        m["rating"] = next((c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].dropna().between(0, 10).all() and df[c].nunique() <= 11), None)
    return m


# ============================================================== lexicons
LEX = {}
for w, v in {"love": 2, "loved": 2, "great": 1.5, "excellent": 2, "amazing": 2, "awesome": 2, "fantastic": 2, "perfect": 2, "good": 1, "nice": 1,
             "best": 2, "happy": 1.5, "satisfied": 1.5, "recommend": 1.5, "reliable": 1.5, "fast": 1, "easy": 1.2, "intuitive": 1.5, "sturdy": 1.5,
             "durable": 1.5, "smooth": 1.2, "impressed": 1.7, "worth": 1.2, "helpful": 1.5, "friendly": 1.2, "responsive": 1.2, "comfortable": 1.2,
             "crisp": 1.2, "solid": 1.2, "brilliant": 2, "delighted": 2, "pleased": 1.5, "affordable": 1.2, "quick": 1, "flawless": 2, "superb": 2,
             "wonderful": 2, "stable": 1, "seamless": 1.6, "premium": 1, "bargain": 1.3, "resolved": 1.3, "polite": 1}.items():
    LEX[w] = v
for w, v in {"bad": -1.5, "poor": -1.5, "terrible": -2, "awful": -2, "worst": -2.2, "horrible": -2, "hate": -2, "hated": -2, "disappointed": -1.8,
             "disappointing": -1.8, "useless": -2, "broken": -1.8, "broke": -1.6, "defective": -2, "slow": -1.2, "laggy": -1.4, "lag": -1.2,
             "crash": -1.6, "crashes": -1.6, "crashing": -1.6, "freeze": -1.4, "freezes": -1.4, "glitch": -1.3, "glitchy": -1.4, "bug": -1.2, "bugs": -1.2,
             "buggy": -1.4, "expensive": -1.2, "overpriced": -1.8, "pricey": -1, "flimsy": -1.6, "cheap": -.8, "late": -1.2, "delayed": -1.3,
             "damaged": -1.8, "missing": -1.2, "confusing": -1.3, "complicated": -1.2, "frustrating": -1.7, "annoying": -1.4, "unacceptable": -2,
             "ridiculous": -1.7, "scam": -2.2, "rude": -1.7, "ignored": -1.5, "unresponsive": -1.6, "drains": -1.5, "drain": -1.4, "drained": -1.5,
             "overheating": -2, "overheats": -2, "hot": -1, "dead": -1.8, "died": -1.8, "fails": -1.6, "failed": -1.6, "failure": -1.7, "unsafe": -2,
             "dangerous": -2, "refund": -.8, "regret": -1.8, "waste": -1.8, "wasted": -1.8, "disconnects": -1.5, "disconnecting": -1.5, "noisy": -1,
             "scratched": -1.2, "cracked": -1.5, "stuck": -1.2, "worse": -1.5, "unreliable": -1.8, "mediocre": -1, "underwhelming": -1.3, "worried": -1.2}.items():
    LEX[w] = v
PHR = {"stopped working": -2.2, "waste of money": -2.2, "not worth": -1.6, "highly recommend": 2.2, "love it": 2, "falls apart": -2, "never again": -2,
       "no response": -1.8, "never replied": -1.8, "does not work": -1.8, "doesn't work": -1.8, "works great": 1.8, "five stars": 2, "worth every": 2}
NEGATORS = {"not", "no", "never", "hardly", "without", "isn't", "wasn't", "don't", "didn't", "doesn't", "can't", "won't", "couldn't", "cannot", "aren't"}
INTENS = {"very": 1.4, "really": 1.3, "extremely": 1.6, "so": 1.2, "totally": 1.3, "absolutely": 1.5, "too": 1.2, "super": 1.3, "slightly": .6, "somewhat": .7}

ASPECTS = {
    "Price & Value": r"pric|cost|expensiv|cheap|overpric|value|money|afford|subscription|fee\b|charged",
    "Product Quality": r"quality|build|material|flimsy|sturdy|defect|crack|scratch|durab|broke|broken|fell apart",
    "Delivery": r"deliver|shipping|shipped|arriv|courier|package|packag|tracking|transit",
    "Customer Support": r"support|customer service|agent|representative|helpdesk|refund|warranty|replacement|ticket|response|replied",
    "Ease of Use": r"easy to|setup|set up|\bapp\b|interface|intuitive|confusing|instructions|pairing|bluetooth|\bui\b|connect",
    "Performance": r"performance|speed|slow|lag|crash|freez|noise|noisy|sound|signal|overheat|\bhot\b",
    "Battery & Power": r"batter|charg|drain|power|lasts",
    "Features": r"feature|function|option|compatib|wish|missing",
    "Reliability": r"stopped working|\bdied\b|\bdead\b|reliab|fail|firmware|update|\bbug|glitch|disconnect",
}
ASP_RX = {k: re.compile(v, re.I) for k, v in ASPECTS.items()}
STAGE = {"Price & Value": "1 Discover & Buy", "Delivery": "2 Delivery", "Ease of Use": "3 Setup & Onboarding", "Product Quality": "4 Product Usage",
         "Performance": "4 Product Usage", "Battery & Power": "4 Product Usage", "Features": "4 Product Usage", "Reliability": "4 Product Usage",
         "Customer Support": "5 Support & Service"}
ROUTE = {"Price & Value": ("Pricing & Billing", "Finance / Pricing"), "Product Quality": ("Product Defect", "Quality Engineering"),
         "Delivery": ("Logistics Issue", "Supply Chain"), "Customer Support": ("Service Failure", "CX Operations"),
         "Ease of Use": ("UX / Onboarding", "Product Design"), "Performance": ("Performance Issue", "Engineering"),
         "Battery & Power": ("Hardware: Battery", "Hardware Engineering"), "Features": ("Feature Gap", "Product Management"),
         "Reliability": ("Reliability / Firmware", "Engineering QA")}
EMO = {"Joy": r"love|great|amazing|happy|delight|perfect|awesome|excellent|fantastic|pleased|wonderful",
       "Trust": r"reliab|trust|recommend|depend|honest|solid|consisten",
       "Anger": r"angry|furious|terrible|worst|scam|ridiculous|unacceptable|outrage|horrible|hate|rude",
       "Frustration": r"frustrat|annoy|waste|struggl|stuck|useless|again and again|keeps",
       "Disappointment": r"disappoint|let down|underwhelm|regret|expected|meh\b",
       "Anxiety": r"worr|concern|unsafe|dangerous|scar|afraid|risk|overheat|\bhot\b",
       "Surprise": r"surpris|unexpected|\bwow\b|shocked"}
EMO_RX = {k: re.compile(v, re.I) for k, v in EMO.items()}
INTENT = [("Churn Risk", r"cancel|switch(ing)? to|going back to|never buy|leaving|uninstall|done with|return(ing|ed)?\b|refund|moving to|considering (zenith|aurora|another|a different)"),
          ("Support Request", r"contact|no response|nobody|waiting for|ticket|can anyone|need help|please help|never replied"),
          ("Feature Request", r"wish|should add|would be nice|please add|hope they|needs a|if only"),
          ("Inquiry", r"\?|how (do|can|does)"),
          ("Advocacy", r"recommend|buy again|worth it|five stars|love it|must[- ]buy")]
INT_RX = [(k, re.compile(v, re.I)) for k, v in INTENT]
STOP = {"the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "it", "this", "that", "i", "my", "me", "we", "to", "of", "in", "on", "for", "with", "so",
        "be", "have", "has", "had", "at", "as", "very", "just", "really", "product", "bought", "buy", "got", "one", "would", "get", "use", "used", "like", "after",
        "its", "it's", "i'm", "you", "your", "they", "them", "than", "then", "out", "up", "from", "by", "too", "all", "can", "will", "not", "no", "still", "also", "been",
        "when", "what", "month", "months", "week", "weeks", "day", "days", "time", "do", "did", "does", "if", "about", "now", "even", "much", "more", "some", "any", "ever", "only", "while", "into", "over", "there", "their", "am"}


# ============================================================== enrichment
def sent_score(text):
    t = str(text).lower()
    s = 0.0
    for p, w in PHR.items():
        if p in t:
            s += w
            t = t.replace(p, " ")
    tk = re.findall(r"[a-z']+", t)
    for i, w in enumerate(tk):
        v = LEX.get(w)
        if v is None:
            continue
        for p in tk[max(0, i - 3):i]:
            if p in NEGATORS:
                v *= -.8
                break
        if i and tk[i - 1] in INTENS:
            v *= INTENS[tk[i - 1]]
        s += v
    return float(np.tanh(s / 2.2))


def split_sents(t):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|;|\bbut\b|\bhowever\b", str(t)) if len(x.strip()) > 3]


def enrich(df, m):
    r = pd.DataFrame({"Text": df[m["text"]].astype(str)})
    r["Date"] = pd.to_datetime(df[m["date"]], errors="coerce") if m.get("date") else pd.NaT
    r["Rating"] = pd.to_numeric(df[m["rating"]], errors="coerce") if m.get("rating") else np.nan
    for k, d in [("product", "All products"), ("brand", "Our brand"), ("channel", "Unknown"), ("region", "Unknown")]:
        r[k.capitalize()] = df[m[k]].astype(str).fillna(d) if m.get(k) else d
    lex = r.Text.map(sent_score)
    if r.Rating.notna().sum() > 10 and r.Rating.max() > r.Rating.min():
        rn = 2 * (r.Rating - r.Rating.min()) / (r.Rating.max() - r.Rating.min()) - 1
        r["Sentiment"] = np.where(rn.notna(), .6 * lex + .4 * rn, lex)
    else:
        r["Sentiment"] = lex
    r["Label"] = np.select([r.Sentiment > .15, r.Sentiment < -.15], ["Positive", "Negative"], "Neutral")
    cnt = pd.DataFrame({k: r.Text.map(lambda t, rx=rx: len(rx.findall(t))) for k, rx in EMO_RX.items()})
    r["Emotion"] = np.where(cnt.max(axis=1) > 0, cnt.idxmax(axis=1), "Neutral")
    r.loc[(r.Emotion == "Neutral") & (r.Label == "Negative"), "Emotion"] = "Disappointment"
    r.loc[(r.Emotion == "Neutral") & (r.Label == "Positive"), "Emotion"] = "Joy"

    def intent(t, lab):
        for k, rx in INT_RX:
            if rx.search(t):
                return k
        return "Complaint" if lab == "Negative" else "Praise" if lab == "Positive" else "Comment"
    r["Intent"] = [intent(t, l) for t, l in zip(r.Text, r.Label)]
    rows = []
    for i, t in zip(r.index, r.Text):
        for s in split_sents(t):
            for a, rx in ASP_RX.items():
                if rx.search(s):
                    rows.append((i, a, sent_score(s), s))
    asp = pd.DataFrame(rows, columns=["idx", "Aspect", "Sentiment", "Sentence"])
    if len(asp):
        asp = asp.merge(r[["Date", "Product", "Brand", "Channel", "Region", "Label"]], left_on="idx", right_index=True)
        asp["Neg"] = asp.Sentiment < -.15
        prim = asp[asp.Neg].sort_values("Sentiment").drop_duplicates("idx").set_index("idx").Aspect
        r["Primary"] = prim.reindex(r.index)
    else:
        r["Primary"] = np.nan
    r["Aspects"] = asp.groupby("idx").Aspect.agg(lambda x: ", ".join(sorted(set(x)))).reindex(r.index).fillna("") if len(asp) else ""
    neg = r.Label == "Negative"
    r["Category"] = np.where(neg, r.Primary.map(lambda a: ROUTE.get(a, ("General Feedback", "CX Operations"))[0]), "")
    r["Team"] = np.where(neg, r.Primary.map(lambda a: ROUTE.get(a, ("General Feedback", "CX Operations"))[1]), "")
    low = ((r.Rating.max() - r.Rating) / (r.Rating.max() - r.Rating.min() or 1)).fillna(.5) if r.Rating.notna().any() else pd.Series(.5, index=r.index)
    sev = .45 * (-r.Sentiment).clip(0, 1) + .2 * low + .2 * r.Emotion.isin(["Anger", "Anxiety", "Frustration"]) + .15 * (r.Intent == "Churn Risk")
    r["Severity"] = sev.round(3)
    r["Priority"] = np.where(~neg, "", np.select([sev >= .6, sev >= .42], ["P1 Critical", "P2 High"], "P3 Normal"))
    return r, asp


# ============================================================== trends & emerging issues
def windows(rev):
    d = rev.Date.dropna()
    if d.empty:
        return None
    mx, mn = d.max(), d.min()
    rd = max(pd.Timedelta(days=14), (mx - mn) * .15)
    return rev.Date > mx - rd, rev.Date <= mx - rd, mx - rd, mx


def emerging(rev, asp):
    w = windows(rev)
    if w is None or asp.empty:
        return pd.DataFrame()
    rm, bm, cut, mx = w
    R, B = max(rm.sum(), 1), max(bm.sum(), 1)
    out = []
    for a, g in asp[asp.Neg].groupby("Aspect"):
        nr, nb = g.idx.isin(rev.index[rm]).sum(), g.idx.isin(rev.index[bm]).sum()
        p1, p0 = nr / R, nb / B
        p = (nr + nb) / (R + B)
        z = (p1 - p0) / np.sqrt(max(p * (1 - p) * (1 / R + 1 / B), 1e-9))
        status = "🔴 Emerging" if (z > 2.5 and nr >= 5 and p1 > 1.5 * p0) else "🟠 Watch" if z > 1.5 else "🟢 Stable"
        out.append(dict(Aspect=a, Recent_per_100=round(p1 * 100, 1), Baseline_per_100=round(p0 * 100, 1), Change=round(p1 / p0, 2) if p0 else np.inf, Z=round(z, 2), Status=status, Recent_neg=int(nr)))
    return pd.DataFrame(out).sort_values("Z", ascending=False).reset_index(drop=True)


def weekly(rev, asp, aspect):
    a = asp[(asp.Aspect == aspect) & asp.Neg]
    wk = rev.set_index("Date").resample("W").size()
    n = a.set_index("Date").resample("W").size().reindex(wk.index, fill_value=0)
    return (n / wk.replace(0, np.nan) * 100).fillna(0)


def topics(rev, k=6):
    try:
        from sklearn.decomposition import NMF
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    except Exception:
        return pd.DataFrame()
    d = rev[rev.Label == "Negative"]
    d = d if len(d) >= 40 else rev
    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | STOP), ngram_range=(1, 2), min_df=max(3, int(len(d) * .01)), max_df=.5, max_features=3000)
    try:
        X = vec.fit_transform(d.Text)
    except ValueError:
        return pd.DataFrame()
    k = min(k, X.shape[1] // 3, len(d) // 12)
    if k < 2:
        return pd.DataFrame()
    nmf = NMF(k, init="nndsvd", random_state=0, max_iter=400)
    W = nmf.fit_transform(X)
    terms = vec.get_feature_names_out()
    lab = [" · ".join(terms[nmf.components_[i].argsort()[::-1][:4]]) for i in range(k)]
    t = d.assign(Topic=[lab[i] for i in W.argmax(1)])
    w = windows(d)
    rows = []
    for tp, g in t.groupby("Topic"):
        row = dict(Topic=tp, Reviews=len(g), Share=round(len(g) / len(t) * 100, 1), AvgSentiment=round(g.Sentiment.mean(), 2), Top_product=g.Product.mode().iat[0])
        if w is not None:
            sr, sb = g.Date.gt(w[2]).sum() / max(d.Date.gt(w[2]).sum(), 1), g.Date.le(w[2]).sum() / max(d.Date.le(w[2]).sum(), 1)
            row["Trend"] = round(sr / sb, 2) if sb else np.inf
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Reviews", ascending=False).reset_index(drop=True)


# ============================================================== investigation agent
PLAYBOOK = {
    "Battery & Power": [("Triage affected units, collect battery telemetry and thermal logs", "Hardware Engineering", "P1", "48 hours", "Open battery tickets", 15),
                        ("Ship hotfix or roll back the suspect release; pause rollout", "Engineering QA", "P1", "1 week", "Negative battery mentions / 100", 45),
                        ("Proactive outreach and replacement offer for affected customers", "CX Operations", "P2", "2 weeks", "Churn-risk reviews", 20)],
    "Reliability": [("Freeze the release and open an incident with a root-cause owner", "Engineering QA", "P1", "24 hours", "Crash / failure reports", 20),
                    ("Patch and stage the fix to 10% of users, then widen", "Engineering", "P1", "1 week", "Negative reliability mentions / 100", 45),
                    ("Publish a status note and workaround in help centre and replies", "CX Operations", "P2", "3 days", "Repeat contacts", 15)],
    "Customer Support": [("Add surge staffing and set a first-response SLA", "CX Operations", "P1", "1 week", "First response time", 30),
                         ("Introduce macros and auto-routing for the top complaint reasons", "CX Operations", "P2", "2 weeks", "Resolution time", 25),
                         ("Close the loop with every reviewer who mentioned support", "CX Operations", "P2", "2 weeks", "Support sentiment", 15)],
    "Delivery": [("Review carrier performance and reroute problem lanes", "Supply Chain", "P1", "1 week", "Late delivery mentions", 35),
                 ("Improve packaging for transit damage", "Supply Chain", "P2", "4 weeks", "Damage mentions", 25),
                 ("Send proactive delay notifications with tracking", "CX Operations", "P2", "2 weeks", "Delivery sentiment", 15)],
    "Ease of Use": [("Fix the top onboarding drop-offs; add in-app guided setup", "Product Design", "P2", "4 weeks", "Setup complaints", 35),
                    ("Rewrite quick-start guide and add video walkthrough", "CX Operations", "P3", "2 weeks", "Support contacts about setup", 20)],
    "Performance": [("Profile the slowest flows and prioritise fixes in the next sprint", "Engineering", "P1", "2 weeks", "Performance complaints", 35),
                    ("Add monitoring and alerting on key performance indicators", "Engineering QA", "P2", "3 weeks", "Time to detect", 20)],
    "Product Quality": [("Run failure analysis on returned units and tighten supplier QC", "Quality Engineering", "P1", "3 weeks", "Defect mentions / 100", 40),
                        ("Extend warranty handling and fast replacement for affected batches", "CX Operations", "P2", "2 weeks", "Refund rate", 20)],
    "Price & Value": [("Test value messaging, bundles or targeted offers against competitor price points", "Pricing", "P2", "4 weeks", "Price complaints", 25),
                      ("Clarify subscription and fee disclosure at checkout", "Finance / Pricing", "P2", "2 weeks", "Billing complaints", 30)],
    "Features": [("Score requested features by demand and add the top three to the roadmap", "Product Management", "P3", "6 weeks", "Feature-request volume", 20)],
}
TRIG = re.compile(r"(firmware|update|version|release|v)\s*v?\d+(?:\.\d+)*|\b(?:firmware|update|upgrade|software|batch|release)\b", re.I)


def terms(texts):
    c = Counter()
    for t in texts:
        tk = [w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP and len(w) > 2]
        c.update(set(tk))
        c.update(set(f"{a} {b}" for a, b in zip(tk, tk[1:])))
    return c


def investigate(rev, asp, aspect):
    w = windows(rev)
    if w is None:
        return None
    rm, bm, cut, mx = w
    a = asp[(asp.Aspect == aspect)]
    an = a[a.Neg]
    rec, base = an[an.idx.isin(rev.index[rm])], an[an.idx.isin(rev.index[bm])]
    R, B = max(rm.sum(), 1), max(bm.sum(), 1)
    wk = weekly(rev, asp, aspect)
    pre = wk[wk.index <= cut]
    thr = pre.mean() + 2 * (pre.std() or 0) if len(pre) > 3 else pre.mean() * 2
    onset = next((d for d, v in wk[wk.index > cut - pd.Timedelta(days=21)].items() if v > max(thr, .5)), cut)
    ct, cb = terms(rec.Sentence), terms(base.Sentence)
    nr, nb = max(len(rec), 1), max(len(base), 1)
    cause = sorted([(t, c, ((c + 1) / (nr + 2)) / ((cb.get(t, 0) + 1) / (nb + 2))) for t, c in ct.items() if c >= max(3, nr * .06) and t not in aspect.lower()],
                   key=lambda x: -x[2] * np.log(x[1] + 1))[:10]
    prod = []
    for p, g in rev.groupby("Product"):
        pr, pb = g.index.isin(rev.index[rm]), g.index.isin(rev.index[bm])
        n1, n0 = rec.idx.isin(g.index).sum(), base.idx.isin(g.index).sum()
        r1, r0 = n1 / max(pr.sum(), 1) * 100, n0 / max(pb.sum(), 1) * 100
        prod.append(dict(Product=p, Brand=g.Brand.iat[0], Recent_neg=int(n1), Recent_rate=round(r1, 1), Baseline_rate=round(r0, 1), Lift=round(r1 / r0, 1) if r0 else np.inf))
    prod = pd.DataFrame(prod).sort_values(["Recent_neg", "Recent_rate"], ascending=False)
    seg = {}
    for dim in ["Region", "Channel"]:
        g = rec.groupby(dim).size()
        seg[dim] = (g / g.sum() * 100).round(1).sort_values(ascending=False).head(5)
    idx = rec.idx.unique()
    rv = rev.loc[idx]
    trig = Counter(m.group(0).lower() for s in rec.Sentence for m in TRIG.finditer(s))
    trig_b = Counter(m.group(0).lower() for s in base.Sentence for m in TRIG.finditer(s))
    trigger = sorted([(t, c) for t, c in trig.most_common(8) if c / nr > .15 and c / nr > 2 * trig_b.get(t, 0) / nb], key=lambda x: (not any(ch.isdigit() for ch in x[0]), -x[1]))
    acts = list(PLAYBOOK.get(aspect, PLAYBOOK["Customer Support"]))
    if trigger:
        acts.insert(0, (f"Investigate the suspected trigger “{trigger[0][0]}”: compare affected vs unaffected units", acts[0][1], "P1", "48 hours", "Time to root cause", 10))
    exp_red = min(85, sum(x[5] for x in acts[:3]))
    return dict(aspect=aspect, onset=onset, cut=cut, end=mx, recent_neg=len(idx), base_rate=nb / B * 100, recent_rate=nr / R * 100, wk=wk, cause=cause, products=prod, seg=seg,
                emotions=rv.Emotion.value_counts(), intents=rv.Intent.value_counts(), churn=int((rv.Intent == "Churn Risk").sum()),
                rating_drop=(rv.Rating.mean() - rev.loc[rev.index.isin(a.idx) & rev.index.isin(rev.index[bm]), "Rating"].mean()) if rev.Rating.notna().any() else np.nan,
                quotes=rv.sort_values("Severity", ascending=False).head(4)[["Date", "Product", "Rating", "Text"]], trigger=trigger,
                actions=pd.DataFrame(acts, columns=["Action", "Owner", "Priority", "Timeframe", "KPI", "Expected_reduction_%"]), exp_red=exp_red)


# ============================================================== benchmarking & agent
def benchmark(rev, asp):
    g = rev.groupby("Brand").agg(Reviews=("Text", "size"), Rating=("Rating", "mean"), Sentiment=("Sentiment", "mean"),
                                 Pos=("Label", lambda x: (x == "Positive").mean() * 100), Neg=("Label", lambda x: (x == "Negative").mean() * 100))
    g["Sentiment_Index"] = g.Pos - g.Neg
    return g.round(2).sort_values("Sentiment_Index", ascending=False)


def agent(q, ctx):
    rev, asp, em, own = ctx["rev"], ctx["asp"], ctx["em"], ctx["own"]
    l = q.lower()
    asp_hit = next((a for a in ASPECTS if any(w in l for w in a.lower().replace("&", "").split() if len(w) > 3)), None)
    prod_hit = next((p for p in rev.Product.unique() if p.lower() in l), None)
    pos = (rev.Label == "Positive").mean() * 100
    neg = (rev.Label == "Negative").mean() * 100
    if re.search(r"why|root cause|cause|investigat", l):
        a = asp_hit or (em.Aspect.iat[0] if len(em) else None)
        if not a:
            return "Not enough data to investigate."
        c = investigate(rev, asp, a)
        if not c:
            return "A date column is needed to investigate changes over time."
        top = ", ".join(f"“{t}”" for t, _, _ in c["cause"][:5]) or "no distinct terms"
        pr = c["products"].iloc[0]
        return f"**{a}** complaints are {c['recent_rate']:.1f}/100 recently vs {c['base_rate']:.1f} before (onset ≈ {c['onset']:%d %b %Y}). Most associated phrases: {top}. Most affected product: **{pr.Product}** ({pr.Recent_neg} recent negative mentions)." + (f" Suspected trigger: **{c['trigger'][0][0]}**." if c["trigger"] else "")
    if re.search(r"emerg|new issue|spike|rising|trend", l) and len(em):
        e = em[em.Status.str.contains("Emerging|Watch")].head(4)
        return "No emerging complaints detected right now." if e.empty else "Complaints rising fastest:\n\n" + "\n".join(f"- **{r.Aspect}**: {r.Recent_per_100}/100 reviews vs {r.Baseline_per_100} baseline ({r.Change}×) {r.Status}" for r in e.itertuples()) + "\n\nOpen **Investigation Agent** to trace root causes."
    if re.search(r"competitor|benchmark|versus|vs\b|rival", l):
        b = benchmark(rev, asp)
        return "Sentiment index (positive % minus negative %):\n\n" + "\n".join(f"- {i}{' (you)' if i == own else ''}: **{r.Sentiment_Index:.1f}** · rating {r.Rating:.2f}" for i, r in b.iterrows())
    if re.search(r"churn|leave|leaving|switch|at risk", l):
        c = rev[rev.Intent == "Churn Risk"]
        return f"**{len(c)}** reviews show churn intent ({len(c) / len(rev) * 100:.1f}%). Top products: " + ", ".join(f"{k} ({v})" for k, v in c.Product.value_counts().head(3).items()) + "."
    if re.search(r"emotion|angry|feel", l):
        return "Emotion mix:\n\n" + "\n".join(f"- {k}: {v / len(rev) * 100:.1f}%" for k, v in rev.Emotion.value_counts().head(6).items())
    if re.search(r"rout|team|priority|ticket|triage", l):
        n = rev[rev.Priority != ""]
        return "Open complaints by owner:\n\n" + "\n".join(f"- {k}: {v} ({(n[n.Team == k].Priority.str.startswith('P1')).sum()} critical)" for k, v in n.Team.value_counts().items())
    if re.search(r"journey|stage", l):
        j = journey(rev, asp)
        return "Journey sentiment:\n\n" + "\n".join(f"- {s}: {r.Sentiment:.2f} ({int(r.Mentions)} mentions)" for s, r in j.iterrows()) if len(j) else "No aspects detected."
    if re.search(r"worst|best|which product|product", l) and not prod_hit:
        p = rev.groupby("Product").agg(n=("Text", "size"), s=("Sentiment", "mean")).query("n>=5").sort_values("s")
        return "Products ranked by sentiment (lowest first):\n\n" + "\n".join(f"- {i}: {r.s:.2f} ({int(r.n)} reviews)" for i, r in p.head(5).iterrows())
    if re.search(r"recommend|action|plan|fix|what should", l) and len(em):
        c = investigate(rev, asp, em.Aspect.iat[0])
        return f"Top priority: **{em.Aspect.iat[0]}**.\n\n" + "\n".join(f"- {r.Action} ({r.Owner}, {r.Timeframe})" for r in c["actions"].head(4).itertuples()) if c else "Need dates to build a plan."
    if prod_hit:
        g = rev[rev.Product == prod_hit]
        return f"**{prod_hit}**: {len(g)} reviews, sentiment index {((g.Label == 'Positive').mean() - (g.Label == 'Negative').mean()) * 100:.1f}, avg rating {g.Rating.mean():.2f}. Main complaints: " + (", ".join(g.Primary.value_counts().head(3).index) or "none") + "."
    if asp_hit:
        g = asp[asp.Aspect == asp_hit]
        return f"**{asp_hit}** is mentioned in {g.idx.nunique()} reviews with average sentiment {g.Sentiment.mean():.2f}; {g.Neg.mean() * 100:.0f}% of mentions are negative."
    return f"Overall: **{len(rev):,}** reviews, **{pos:.0f}%** positive and **{neg:.0f}%** negative. Ask about emerging complaints, root causes, competitors, churn risk, emotions, routing, journey or a specific product or aspect."


def journey(rev, asp):
    if asp.empty:
        return pd.DataFrame()
    a = asp.assign(Stage=asp.Aspect.map(STAGE))
    return a.groupby("Stage").agg(Mentions=("idx", "size"), Sentiment=("Sentiment", "mean"), NegShare=("Neg", "mean")).round(3)
