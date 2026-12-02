"""Synthetic multi-brand review dataset with an injected emerging complaint (for demos)."""
import numpy as np
import pandas as pd

PRODUCTS = {"Nimbus": ["Pulse Earbuds", "Echo Speaker", "Hub Smart Home"], "Zenith": ["Beat Buds", "Wave Speaker"], "Aurora": ["Orbit Buds", "Sonic Speaker"]}
BASE = {"Nimbus": .66, "Zenith": .6, "Aurora": .72}
T = {
 "Price & Value": (["Great value for the money.", "Fair price for what you get.", "Cheaper than I expected for this quality."], ["Overpriced compared to the competition.", "Too expensive for what it offers.", "Not worth the price."]),
 "Product Quality": (["The build quality is excellent and sturdy.", "Premium materials and a solid finish."], ["Feels flimsy and cheap.", "The case cracked within a month.", "Received a defective unit."]),
 "Delivery": (["Delivery was fast and the packaging was perfect.", "Arrived a day early."], ["Delivery was delayed by two weeks.", "The package arrived damaged.", "Tracking never updated and the courier was late."]),
 "Customer Support": (["Customer support was helpful and quick.", "The support agent resolved my issue fast."], ["Customer support never replied to my ticket.", "Support was rude and unhelpful.", "No response from support for days."]),
 "Ease of Use": (["Setup was easy and the app is intuitive.", "Pairing took seconds."], ["The app is confusing and setup was complicated.", "Bluetooth pairing keeps failing."]),
 "Performance": (["Sound is crisp and the performance is smooth.", "Very fast and responsive."], ["The app is slow and laggy.", "Sound cuts out and the connection lags."]),
 "Battery & Power": (["Battery lasts all day.", "Charging is quick and the battery is great."], ["Battery drains too fast.", "The battery died after a short time."]),
 "Features": (["Love the features and the compatibility.", "Great options and customization."], ["Missing basic features I wish it had.", "Not compatible with my other devices."]),
 "Reliability": (["Rock solid and reliable so far.", "Never had a single glitch."], ["It stopped working after a month.", "Random disconnects and glitches."]),
}
FW = ["Battery drains overnight since the firmware 3.2 update.", "After updating to firmware 3.2 the battery dies in two hours and it gets hot.",
      "Overheating while charging after the latest update, I am worried it is unsafe.", "Firmware 3.2 ruined the battery, it drains even when idle.",
      "Battery life is terrible since the update and the case gets very hot."]
CLOSE_NEG = ["I want a refund.", "Considering switching to Zenith.", "Very disappointed.", "Please fix this soon.", "This is frustrating.", "Never buy again.", ""]
CLOSE_POS = ["Highly recommend!", "Would buy again.", "Love it.", "", ""]
CH = ["Amazon", "Website", "Google Play", "Trustpilot", "App Store"]
RG = ["North America", "Europe", "APAC", "Middle East"]


def sample_reviews(n=2200, seed=11):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp("2026-11-30")
    rows = []
    for i in range(n):
        b = rng.choice(list(PRODUCTS), p=[.5, .25, .25])
        p = rng.choice(PRODUCTS[b])
        d = end - pd.Timedelta(days=int(rng.integers(0, 330)), hours=int(rng.integers(0, 24)))
        late = (end - d).days <= 50
        emerg = b == "Nimbus" and p in ("Pulse Earbuds", "Hub Smart Home") and late and rng.random() < (.5 if p == "Pulse Earbuds" else .3)
        parts = []
        for a in rng.choice(list(T), size=int(rng.integers(1, 4)), replace=False):
            ps = BASE[b] + (-.12 if (b == "Nimbus" and a == "Customer Support" and late) else 0) + (-.1 if b == "Zenith" and a == "Battery & Power" else 0) + (.08 if b == "Aurora" and a == "Customer Support" else 0)
            parts.append(rng.choice(T[a][0] if rng.random() < ps else T[a][1]))
        if emerg:
            parts = [rng.choice(FW)] + parts[:1]
        txt = " ".join(parts)
        neg = emerg or sum(x in sum([v[1] for v in T.values()], []) for x in parts) > len(parts) / 2
        txt += " " + rng.choice(CLOSE_NEG if neg else CLOSE_POS)
        rating = int(np.clip(round(rng.normal(1.6 if neg else 4.5, .7)), 1, 5))
        rows.append(dict(Review_ID=f"R{i + 1:05d}", Date=d.normalize(), Brand=b, Product=f"{b} {p}", Channel=rng.choice(CH), Region=rng.choice(RG), Rating=rating, Review_Text=txt.strip()))
    return pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
