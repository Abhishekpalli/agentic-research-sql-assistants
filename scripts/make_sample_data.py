"""Create the sample SQLite database and research corpus for a FICTIONAL ride-hailing company, "Acme Rides".

All names and numbers are synthetic. The data is built so that a research question
("Why did West region revenue fall in Q3 2025?") needs both the database (the numbers)
and the documents (the reasons), which is what the research agent is for.

    python scripts/make_sample_data.py
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "acme.db"

REGIONS = {"West": ["Seattle", "Portland", "San Francisco"], "East": ["Boston", "New York", "Philadelphia"],
           "South": ["Austin", "Atlanta", "Miami"], "Central": ["Chicago", "Denver", "Minneapolis"]}
PRODUCTS = [("Standard", 1.0), ("XL", 1.6), ("Premium", 2.3)]


def build_db() -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript("""
        create table cities (city_id integer primary key, city text not null, region text not null,
                             launched_on date not null);
        create table drivers (driver_id integer primary key, city_id integer references cities(city_id),
                              joined_on date not null, status text not null);  -- active | churned
        create table rides (ride_id integer primary key, city_id integer references cities(city_id),
                            driver_id integer references drivers(driver_id), ride_date date not null,
                            product text not null, distance_km real not null, fare_usd real not null,
                            rating integer);  -- 1-5, null if not rated
        create table promotions (promo_id integer primary key, region text, start_date date, end_date date,
                                 discount_pct real, name text);
    """)
    rng = random.Random(42)
    cid = 0
    city_ids = {}
    for region, cities in REGIONS.items():
        for c in cities:
            cid += 1
            city_ids[c] = (cid, region)
            con.execute("insert into cities values (?,?,?,?)", (cid, c, region, "2022-03-01"))

    did = 0
    drivers_by_city: dict[int, list[int]] = {}
    for c, (cid, region) in city_ids.items():
        for _ in range(60):
            did += 1
            churned = region == "West" and rng.random() < 0.35  # the West driver-supply problem
            con.execute("insert into drivers values (?,?,?,?)",
                        (did, cid, str(date(2024, 1, 1) + timedelta(days=rng.randint(0, 400))),
                         "churned" if churned else "active"))
            drivers_by_city.setdefault(cid, []).append(did)

    rid = 0
    d = date(2025, 1, 1)
    rows = []
    while d <= date(2025, 12, 31):
        q = (d.month - 1) // 3 + 1
        for c, (cid, region) in city_ids.items():
            base = 40
            if region == "West" and q == 3:
                base = 26          # Q3 West dip: driver shortage + fare cap
            if region == "South" and q >= 3:
                base = 48          # South grows after the Q3 promotion
            n = max(0, int(rng.gauss(base, 5)))
            for _ in range(n):
                rid += 1
                prod, mult = rng.choices(PRODUCTS, weights=[75, 18, 7])[0]
                dist = round(rng.uniform(2, 25), 1)
                fare = 3 + dist * 1.4 * mult
                if region == "West" and q == 3:
                    fare = min(fare, 35.0)  # municipal fare cap pilot
                if region == "South" and date(2025, 7, 1) <= d <= date(2025, 8, 31):
                    fare *= 0.85            # promo
                rating = rng.choice([None, 3, 4, 4, 5, 5, 5])
                if region == "West" and q == 3 and rating:
                    rating = max(1, rating - rng.choice([0, 1, 1]))  # longer waits, lower ratings
                rows.append((rid, cid, rng.choice(drivers_by_city[cid]), str(d), prod, dist, round(fare, 2),
                             rating))
        d += timedelta(days=1)
    con.executemany("insert into rides values (?,?,?,?,?,?,?,?)", rows)
    con.executemany("insert into promotions values (?,?,?,?,?,?)", [
        (1, "South", "2025-07-01", "2025-08-31", 15.0, "Summer in the South"),
        (2, "East", "2025-11-20", "2025-12-05", 10.0, "Holiday Rides"),
    ])
    con.commit()
    con.close()
    print(f"wrote {DB} ({len(rows):,} rides)")


DOCS = {
    "2025-07-ops-review-west.md": """# West Region Ops Review, July 2025 (fictional)

Driver supply in Seattle and Portland fell sharply in late June. Exit interviews point to two causes:
a competitor's sign-up bonus of $1,500 and new parking restrictions near the Seattle waterfront.
Average pickup wait time rose from 4.1 to 7.8 minutes. Ops expects completed rides in the West to stay
roughly 30-35% below Q2 levels until the driver referral program launches in October.
""",
    "2025-06-policy-fare-cap.md": """# Policy Note: San Francisco and Seattle Fare Cap Pilot (fictional)

From 1 July to 30 September 2025, a municipal pilot caps any single ride fare at $35 in participating
West cities. Finance estimates the cap lowers average fare per ride by 6-9% in those cities, mostly on
long XL and Premium trips. The pilot ends on 30 September unless renewed.
""",
    "2025-09-marketing-south-promo.md": """# Marketing Recap: Summer in the South (fictional)

The 15% discount ran from 1 July to 31 August 2025 across Austin, Atlanta and Miami. Ride volume rose
about 20% during the promotion and, unusually, stayed elevated in September after the discount ended.
Customer surveys credit faster pickups and the new airport partnership in Austin.
""",
    "2025-10-driver-referral-launch.md": """# Driver Referral Program Launch (fictional)

Launched 1 October 2025 in the West region: $800 for the referrer and $500 for the new driver after
50 completed rides. Early data shows 140 new West drivers in the first three weeks. Target is to bring
West ride volume back to Q2 levels by mid-Q4.
""",
    "2025-q3-board-memo.md": """# Q3 2025 Board Memo (excerpt, fictional)

Company-wide revenue was roughly flat quarter on quarter. The West decline was offset by growth in the
South. Rider satisfaction (average rating) dipped in the West, which the team links to longer waits.
Key risks for Q4: renewal of the fare cap pilot, and competitor incentives in the East.
""",
}


def build_corpus() -> None:
    out = ROOT / "corpus"
    out.mkdir(exist_ok=True)
    for name, text in DOCS.items():
        (out / name).write_text(text)
    print(f"wrote {len(DOCS)} documents to {out}")


if __name__ == "__main__":
    build_db()
    build_corpus()
