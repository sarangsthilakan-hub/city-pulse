from pathlib import Path
import numpy as np
import pandas as pd


WORD_TO_NUMBER = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

PAYMENT_MAP = {
    "cc": "Credit Card",
    "credit card": "Credit Card",
    "dc": "Debit Card",
    "debit card": "Debit Card",
    "wallet": "Digital Wallet",
    "digital wallet": "Digital Wallet",
    "upi": "UPI",
    "cash": "Cash",
}

CITY_MAP = {
    "mumabi": "Mumbai",
    "mumbai": "Mumbai",
    "pune": "Pune",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
}

ZONE_MAP = {
    "Mumbai": "West",
    "Pune": "West",
    "Bengaluru": "South",
    "Hyderabad": "South",
    "Delhi": "North",
}


def normalize_payment(value):
    if pd.isna(value) or str(value).strip() == "":
        return "Unknown"
    key = str(value).strip().lower()
    if key in PAYMENT_MAP:
        return PAYMENT_MAP[key]
    return str(value).strip().title()


def normalize_city(value):
    if pd.isna(value) or str(value).strip() == "":
        return np.nan
    key = str(value).strip().lower()
    if key in CITY_MAP:
        return CITY_MAP[key]
    return str(value).strip().title()


def normalize_segment(value):
    if pd.isna(value) or str(value).strip() == "":
        return "Regular"
    cleaned = str(value).strip().lower()
    if cleaned == "vip":
        return "VIP"
    return cleaned.title()


def parse_quantity(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in WORD_TO_NUMBER:
        return float(WORD_TO_NUMBER[text])
    try:
        return float(text)
    except ValueError:
        return np.nan


def parse_price(value):
    if pd.isna(value):
        return np.nan
    cleaned = str(value).replace("$", "").replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def parse_delivery_days(value):
    if pd.isna(value):
        return np.nan
    cleaned = str(value).strip().lower().replace("days", "").replace("day", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def parse_discount(value):
    if pd.isna(value) or str(value).strip() == "":
        return 0.0
    text = str(value).strip()
    if text.endswith("%"):
        try:
            rate = float(text[:-1].strip()) / 100.0
        except ValueError:
            return 0.0
    else:
        try:
            rate = float(text)
        except ValueError:
            return 0.0
        if rate > 1.0:
            rate = rate / 100.0

    if rate < 0.0 or rate > 0.80:
        return 0.0
    return round(rate, 4)


def main():
    base_dir = Path(__file__).resolve().parent.parent
    raw_path = base_dir / "data" / "raw_data.csv"
    out_path = base_dir / "data" / "cleaned_data.csv"

    df = pd.read_csv(raw_path)
    initial_count = len(df)

    # 1. Deduplication
    df = df.drop_duplicates()
    after_exact_dedup = len(df)
    df = df.drop_duplicates(subset=["Transaction_ID"], keep="first")
    after_id_dedup = len(df)

    # 2. Whitespace & Text Casing Standardization
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    df["Customer_Segment"] = df["Customer_Segment"].apply(normalize_segment)
    df["Product_Category"] = df["Product_Category"].apply(
        lambda v: v.title() if isinstance(v, str) else v
    )
    df["Order_Status"] = df["Order_Status"].apply(
        lambda v: v.title() if isinstance(v, str) else v
    )
    df["Payment_Method"] = df["Payment_Method"].apply(normalize_payment)

    # 3. Store City Normalization
    df["Store_City"] = df["Store_City"].apply(normalize_city)

    # 4. Multi-Format Date Parsing & Validation
    df["Order_Date"] = pd.to_datetime(
        df["Order_Date"], format="mixed", dayfirst=True, errors="coerce"
    )
    before_date_filter = len(df)
    df = df.dropna(subset=["Order_Date"]).copy()
    dropped_invalid_dates = before_date_filter - len(df)

    # 5. Numeric String Sanitization
    df["Quantity"] = df["Quantity"].apply(parse_quantity)
    df["Unit_Price"] = df["Unit_Price"].apply(parse_price)
    df["Delivery_Days"] = df["Delivery_Days"].apply(parse_delivery_days)

    # 6. Discount Percentage Normalization
    df["Discount_Pct"] = df["Discount_Pct"].apply(parse_discount)

    # 7. Domain-Driven Missing Value Imputation
    for idx, row in df.iterrows():
        zone_val = row["Store_Zone"]
        if pd.isna(zone_val) or str(zone_val).strip() == "":
            city_val = row["Store_City"]
            if city_val in ZONE_MAP:
                df.at[idx, "Store_Zone"] = ZONE_MAP[city_val]
            else:
                df.at[idx, "Store_Zone"] = "Unknown"

    df["Customer_ID"] = df["Customer_ID"].fillna("GUEST")
    df.loc[df["Customer_ID"].astype(str).str.strip() == "", "Customer_ID"] = "GUEST"
    df["Customer_Segment"] = df["Customer_Segment"].apply(normalize_segment)

    df.loc[df["Unit_Price"] <= 0, "Unit_Price"] = np.nan
    sku_medians = df.groupby("Product_SKU")["Unit_Price"].median()
    overall_price_median = float(df["Unit_Price"].median())
    for idx, row in df.iterrows():
        if pd.isna(row["Unit_Price"]):
            sku = row["Product_SKU"]
            if sku in sku_medians and not pd.isna(sku_medians[sku]):
                df.at[idx, "Unit_Price"] = round(float(sku_medians[sku]), 2)
            else:
                df.at[idx, "Unit_Price"] = round(overall_price_median, 2)

    # 8. Quantity & Delivery Outlier Handling
    before_qty_filter = len(df)
    df = df[(df["Quantity"] > 0) & (df["Quantity"] <= 100)].copy()
    dropped_invalid_qty = before_qty_filter - len(df)
    df["Quantity"] = df["Quantity"].astype(int)

    df.loc[df["Delivery_Days"] < 0, "Delivery_Days"] = np.nan
    delivery_median = int(round(float(df["Delivery_Days"].median())))
    df["Delivery_Days"] = df["Delivery_Days"].fillna(delivery_median).astype(int)

    # 9. Customer Rating Validation & Imputation
    df.loc[(df["Customer_Rating"] < 1.0) | (df["Customer_Rating"] > 5.0), "Customer_Rating"] = np.nan
    cat_rating_medians = df.groupby("Product_Category")["Customer_Rating"].median()
    overall_rating_median = round(float(df["Customer_Rating"].median()), 1)
    for idx, row in df.iterrows():
        if pd.isna(row["Customer_Rating"]):
            cat = row["Product_Category"]
            if cat in cat_rating_medians and not pd.isna(cat_rating_medians[cat]):
                df.at[idx, "Customer_Rating"] = round(float(cat_rating_medians[cat]), 1)
            else:
                df.at[idx, "Customer_Rating"] = overall_rating_median
    df["Customer_Rating"] = df["Customer_Rating"].round(1)

    # 10. Feature Engineering & Clean Export
    df["Gross_Revenue"] = (df["Quantity"] * df["Unit_Price"]).round(2)
    df["Net_Revenue"] = (df["Gross_Revenue"] * (1.0 - df["Discount_Pct"])).round(2)
    df["Order_Month"] = df["Order_Date"].dt.strftime("%Y-%m")
    df["Order_DayOfWeek"] = df["Order_Date"].dt.day_name()

    remaining_nulls = int(df.isna().sum().sum())
    assert remaining_nulls == 0, f"Expected 0 nulls, found {remaining_nulls}"

    df.to_csv(out_path, index=False)

    print("=== City Pulse Cleaning Audit Log ===")
    print(f"Initial raw rows:            {initial_count}")
    print(f"Removed exact duplicates:    {initial_count - after_exact_dedup}")
    print(f"Removed duplicate IDs:       {after_exact_dedup - after_id_dedup}")
    print(f"Removed invalid/null dates:  {dropped_invalid_dates}")
    print(f"Removed invalid quantities:  {dropped_invalid_qty}")
    print(f"Final cleaned rows:          {len(df)}")
    print(f"Final columns:               {len(df.columns)}")
    print(f"Remaining null values:       {remaining_nulls}")
    print(f"Saved cleaned file to:       {out_path}")


if __name__ == "__main__":
    main()