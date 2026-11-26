"""Build the labelled transaction dataset and a sample bank statement.

The data is synthetic: real merchant names wrapped in the kind of noise that
shows up in bank statement descriptions (POS/AUTH tags, store numbers,
reference IDs, card-processor prefixes). Generating it from a script keeps it
reproducible and makes it easy to see exactly what the model was trained on.

Run:  python data/build_dataset.py
"""
from pathlib import Path
import random

import numpy as np
import pandas as pd

SEED = 42
OUT_DIR = Path(__file__).parent

MERCHANTS = {
    "Transport": [
        "UBER TRIP", "LYFT RIDE", "CHEVRON", "SHELL OIL", "EXXONMOBIL", "BART",
        "CLIPPER CARD", "AMTRAK", "SPOTHERO PARKING", "BP GAS", "MTA NYCT", "ARCO",
    ],
    "Dining": [
        "STARBUCKS", "MCDONALDS", "DOMINOS PIZZA", "DOORDASH", "CHIPOTLE", "TACO BELL",
        "UBER EATS", "SUBWAY", "PANERA BREAD", "DUNKIN", "GRUBHUB", "CHICK FIL A",
    ],
    "Entertainment": [
        "NETFLIX COM", "SPOTIFY USA", "AMC THEATRES", "STEAM GAMES", "DISNEY PLUS", "HULU",
        "PRIME VIDEO", "TICKETMASTER", "HBO MAX", "APPLE TV", "XBOX LIVE", "REGAL CINEMAS",
    ],
    "Groceries": [
        "WHOLE FOODS MKT", "SAFEWAY", "WALMART SUPERCENTER", "TRADER JOES", "KROGER", "COSTCO WHSE",
        "ALDI", "PUBLIX", "SPROUTS FARMERS MKT", "INSTACART", "HEB GROCERY", "WEGMANS",
    ],
    "Utilities": [
        "PG&E", "COMCAST XFINITY", "VERIZON WIRELESS", "AT&T MOBILITY", "CITY WATER DEPT", "T-MOBILE",
        "CON EDISON", "DUKE ENERGY", "SPECTRUM INTERNET", "WASTE MANAGEMENT", "SOCAL GAS", "GOOGLE FIBER",
    ],
    "Income": [
        "DIRECT DEP PAYROLL", "ADP PAYROLL", "GUSTO PAY", "STRIPE TRANSFER", "IRS TREAS TAX REF",
        "INTEREST PAYMENT", "ZELLE FROM", "VENMO CASHOUT", "PAYPAL TRANSFER", "DIVIDEND CREDIT",
        "SQUARE INC DEPOSIT", "FREELANCE INVOICE PMT",
    ],
}

# Noise patterns seen in real statement descriptions. {m} = merchant, {n} = number.
TEMPLATES = [
    "{m}",
    "{m} POS {n}",
    "{m} #{n}",
    "{m} *{id}",
    "SQ *{m}",
    "PURCHASE AUTHORIZED ON {d} {m}",
    "{m} AUTH {n}",
    "{m} {city}",
    "CHECKCARD {d} {m} {n}",
    "{m} PENDING",
]
INCOME_TEMPLATES = [
    "{m}",
    "{m} {n}",
    "{m} REF {id}",
    "ACH CREDIT {m}",
    "{m} PPD ID {n}",
    "{m} {d}",
]
CITIES = ["SAN FRANCISCO CA", "NEW YORK NY", "AUSTIN TX", "SEATTLE WA", "CHICAGO IL"]
VARIANTS_PER_MERCHANT = 5
HELD_OUT_PER_CATEGORY = 3  # whole merchants kept out of training


def noisy(merchant: str, category: str, rng: random.Random) -> str:
    templates = INCOME_TEMPLATES if category == "Income" else TEMPLATES
    return rng.choice(templates).format(
        m=merchant,
        n=rng.randint(100, 99999),
        id="".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789", k=8)),
        d=f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}",
        city=rng.choice(CITIES),
    )


def build_labelled(rng: random.Random) -> pd.DataFrame:
    rows = []
    for category, merchants in MERCHANTS.items():
        held_out = set(rng.sample(merchants, HELD_OUT_PER_CATEGORY))
        for merchant in merchants:
            split = "test" if merchant in held_out else "train"
            for _ in range(VARIANTS_PER_MERCHANT):
                rows.append({
                    "description": noisy(merchant, category, rng),
                    "merchant": merchant,
                    "category": category,
                    "split": split,
                })
    return pd.DataFrame(rows)


def build_sample_statement(rng: random.Random) -> pd.DataFrame:
    """A month of transactions. Amount sign: negative = money out, positive = money in."""
    np_rng = np.random.default_rng(SEED)
    picks = []
    for category, merchants in MERCHANTS.items():
        n = 2 if category == "Income" else 5
        picks += [(category, m) for m in rng.sample(merchants, n)]
    rng.shuffle(picks)
    dates = sorted(pd.to_datetime("2026-08-01") + pd.to_timedelta(np_rng.integers(0, 31, len(picks)), unit="D"))
    rows = []
    for date, (category, merchant) in zip(dates, picks):
        if category == "Income":
            amount = round(float(np_rng.uniform(800, 3200)), 2)
        elif category == "Utilities":
            amount = -round(float(np_rng.uniform(40, 180)), 2)
        else:
            amount = -round(float(np_rng.uniform(5, 140)), 2)
        rows.append({"Date": date.date().isoformat(),
                     "Transaction Details": noisy(merchant, category, rng),
                     "Amount": amount})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = random.Random(SEED)
    labelled = build_labelled(rng)
    labelled.to_csv(OUT_DIR / "transactions_labeled.csv", index=False)
    statement = build_sample_statement(rng)
    statement.to_csv(OUT_DIR / "sample_statement.csv", index=False)
    print(f"labelled: {len(labelled)} rows "
          f"({(labelled.split == 'train').sum()} train / {(labelled.split == 'test').sum()} test)")
    print(f"sample statement: {len(statement)} rows")
