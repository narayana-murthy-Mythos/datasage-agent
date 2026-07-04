"""Generate a sample e-commerce orders dataset for demoing DataSage."""

import random
from datetime import datetime, timedelta

import pandas as pd

PRODUCTS = {
    "Wireless Earbuds": ("Electronics", 79.99),
    "Mechanical Keyboard": ("Electronics", 129.00),
    "USB-C Hub": ("Electronics", 44.50),
    "Yoga Mat": ("Fitness", 35.00),
    "Dumbbell Set": ("Fitness", 89.99),
    "Running Shoes": ("Fitness", 119.95),
    "French Press": ("Home", 29.99),
    "Scented Candle": ("Home", 18.50),
    "Desk Lamp": ("Home", 39.99),
    "Graphic Novel": ("Books", 24.99),
    "Cookbook": ("Books", 32.00),
}

REGIONS = ["West", "East", "Midwest", "South"]
CHANNELS = ["Web", "Mobile App", "Marketplace"]


def generate_orders(n: int = 800, days: int = 180, seed: int = 7) -> pd.DataFrame:
    random.seed(seed)
    end = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    rows = []
    for i in range(n):
        product = random.choice(list(PRODUCTS))
        category, price = PRODUCTS[product]
        qty = random.choices([1, 2, 3], weights=[70, 22, 8])[0]
        # discounts skew heavier on Marketplace
        channel = random.choice(CHANNELS)
        discount = random.choice([0, 0, 0, 5, 10, 15]) + (5 if channel == "Marketplace" else 0)
        order_date = end - timedelta(
            days=random.randint(0, days),
            hours=random.randint(8, 22),
            minutes=random.randint(0, 59),
        )
        revenue = round(price * qty * (1 - discount / 100), 2)
        rows.append({
            "order_id": 10000 + i,
            "order_date": order_date,
            "product": product,
            "category": category,
            "quantity": qty,
            "unit_price": price,
            "discount_pct": discount,
            "revenue": revenue,
            "region": random.choice(REGIONS),
            "channel": channel,
            "returned": random.random() < (0.09 if category == "Fitness" else 0.04),
        })
    return pd.DataFrame(rows).sort_values("order_date").reset_index(drop=True)


if __name__ == "__main__":
    df = generate_orders()
    df.to_csv("sample_orders.csv", index=False)
    print(f"Wrote {len(df)} orders to sample_orders.csv")
