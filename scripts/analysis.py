from pathlib import Path
import numpy as np
import pandas as pd


DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

SEGMENT_ORDER = ["VIP", "Loyalty", "Regular", "New"]
DISCOUNT_TIER_ORDER = [
    "0% (Full Price)",
    "1%-10% (Low)",
    "11%-20% (Medium)",
    ">20% (Deep)",
]


def classify_discount_tier(discount_pct):
    if discount_pct == 0.0:
        return "0% (Full Price)"
    if discount_pct <= 0.10:
        return "1%-10% (Low)"
    if discount_pct <= 0.20:
        return "11%-20% (Medium)"
    return ">20% (Deep)"


def main():
    base_dir = Path(__file__).resolve().parent.parent
    cleaned_path = base_dir / "data" / "cleaned_data.csv"

    df = pd.read_csv(cleaned_path)
    df["Order_Date"] = pd.to_datetime(df["Order_Date"])

    completed = df[df["Order_Status"] == "Completed"].copy()
    completed["Discount_Amount"] = completed["Gross_Revenue"] - completed["Net_Revenue"]

    total_completed_orders = int(len(completed))
    total_units_sold = int(completed["Quantity"].sum())
    gross_revenue = float(completed["Gross_Revenue"].sum())
    total_discount_amount = float(completed["Discount_Amount"].sum())
    net_revenue = float(completed["Net_Revenue"].sum())
    aov = net_revenue / total_completed_orders if total_completed_orders > 0 else 0.0

    # 1. Executive Topline KPIs
    print("=== 1. EXECUTIVE TOPLINE KPIs (COMPLETED ORDERS) ===")
    kpi_df = pd.DataFrame(
        [
            {
                "Completed_Orders": total_completed_orders,
                "Total_Units_Sold": total_units_sold,
                "Gross_Revenue": round(gross_revenue, 2),
                "Total_Discount_Amount": round(total_discount_amount, 2),
                "Net_Revenue": round(net_revenue, 2),
                "AOV": round(aov, 2),
            }
        ]
    )
    print(kpi_df.to_string(index=False))

    # 2. City & Zone Revenue Leaderboard
    print("\n=== 2. CITY & ZONE REVENUE LEADERBOARD ===")
    city_lb = (
        completed.groupby(["Store_Zone", "Store_City"], as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Units=("Quantity", "sum"),
            Gross_Revenue=("Gross_Revenue", "sum"),
            Net_Revenue=("Net_Revenue", "sum"),
        )
    )
    city_lb["AOV"] = (city_lb["Net_Revenue"] / city_lb["Orders"]).round(2)
    city_lb["Revenue_Share_Pct"] = (city_lb["Net_Revenue"] / net_revenue * 100.0).round(2)
    city_lb = city_lb.sort_values("Net_Revenue", ascending=False).reset_index(drop=True)
    print(city_lb.to_string(index=False))

    zone_lb = (
        completed.groupby("Store_Zone", as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Net_Revenue=("Net_Revenue", "sum"),
        )
    )
    zone_lb["AOV"] = (zone_lb["Net_Revenue"] / zone_lb["Orders"]).round(2)
    zone_lb["Revenue_Share_Pct"] = (zone_lb["Net_Revenue"] / net_revenue * 100.0).round(2)
    zone_lb = zone_lb.sort_values("Net_Revenue", ascending=False).reset_index(drop=True)
    print("\nZone Leaderboard:")
    print(zone_lb.to_string(index=False))

    # 3. Category & Top SKU Performance
    print("\n=== 3. CATEGORY & TOP SKU PERFORMANCE ===")
    cat_perf = (
        completed.groupby("Product_Category", as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Units_Sold=("Quantity", "sum"),
            Net_Revenue=("Net_Revenue", "sum"),
            Avg_Discount_Pct=("Discount_Pct", lambda s: round(float(s.mean()) * 100.0, 2)),
        )
    )
    cat_perf["Revenue_Share_Pct"] = (cat_perf["Net_Revenue"] / net_revenue * 100.0).round(2)
    cat_perf = cat_perf.sort_values("Net_Revenue", ascending=False).reset_index(drop=True)
    print(cat_perf.to_string(index=False))

    top_skus = (
        completed.groupby(["Product_SKU", "Product_Category"], as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Units_Sold=("Quantity", "sum"),
            Net_Revenue=("Net_Revenue", "sum"),
        )
        .sort_values("Net_Revenue", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )
    print("\nTop 5 SKUs by Net Revenue:")
    print(top_skus.to_string(index=False))

    # 4. Monthly Revenue Trend & MoM Growth
    print("\n=== 4. MONTHLY REVENUE TREND & MoM GROWTH ===")
    months_2025 = [f"2025-{m:02d}" for m in range(1, 13)]
    monthly = (
        completed.groupby("Order_Month", as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Net_Revenue=("Net_Revenue", "sum"),
        )
        .set_index("Order_Month")
        .reindex(months_2025, fill_value=0)
        .reset_index()
        .rename(columns={"index": "Order_Month"})
    )
    monthly["MoM_Growth_Pct"] = (monthly["Net_Revenue"].pct_change() * 100.0).round(2)
    print(monthly.to_string(index=False))

    # 5. Day-of-Week Shopping Behavior
    print("\n=== 5. DAY-OF-WEEK SHOPPING BEHAVIOR ===")
    dow = (
        completed.groupby("Order_DayOfWeek", as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Net_Revenue=("Net_Revenue", "sum"),
        )
        .set_index("Order_DayOfWeek")
        .reindex(DAY_ORDER)
        .reset_index()
    )
    dow["AOV"] = (dow["Net_Revenue"] / dow["Orders"]).round(2)
    print(dow.to_string(index=False))

    completed["Day_Type"] = np.where(
        completed["Order_DayOfWeek"].isin(["Saturday", "Sunday"]),
        "Weekend",
        "Weekday",
    )
    wk_summary = (
        completed.groupby("Day_Type", as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Net_Revenue=("Net_Revenue", "sum"),
        )
    )
    wk_summary["AOV"] = (wk_summary["Net_Revenue"] / wk_summary["Orders"]).round(2)
    print("\nWeekday vs Weekend:")
    print(wk_summary.to_string(index=False))

    # 6. Customer Segment Value & Repeat Rate
    print("\n=== 6. CUSTOMER SEGMENT VALUE & REPEAT RATE ===")
    seg_summary = (
        completed.groupby("Customer_Segment", as_index=False)
        .agg(
            Completed_Orders=("Transaction_ID", "count"),
            Net_Revenue=("Net_Revenue", "sum"),
            Avg_Discount_Pct=("Discount_Pct", lambda s: round(float(s.mean()) * 100.0, 2)),
        )
        .set_index("Customer_Segment")
        .reindex(SEGMENT_ORDER)
        .reset_index()
    )
    seg_summary["AOV"] = (seg_summary["Net_Revenue"] / seg_summary["Completed_Orders"]).round(2)

    non_guest = completed[completed["Customer_ID"] != "GUEST"]
    repeat_map = {}
    for seg in SEGMENT_ORDER:
        seg_orders = non_guest[non_guest["Customer_Segment"] == seg]
        cust_counts = seg_orders.groupby("Customer_ID")["Transaction_ID"].count()
        if len(cust_counts) > 0:
            repeat_map[seg] = round(float((cust_counts > 1).sum()) / len(cust_counts) * 100.0, 2)
        else:
            repeat_map[seg] = 0.0

    seg_summary["Repeat_Customer_Rate_Pct"] = seg_summary["Customer_Segment"].map(repeat_map)
    print(seg_summary.to_string(index=False))

    # 7. Order Fulfillment & Return/Cancellation Audit
    print("\n=== 7. ORDER FULFILLMENT & RETURN/CANCELLATION AUDIT ===")
    overall_status = (df["Order_Status"].value_counts(normalize=True) * 100.0).round(2)
    print("Overall Order Status Share (%):")
    print(overall_status.to_string())

    cat_status = (
        pd.crosstab(df["Product_Category"], df["Order_Status"], normalize="index") * 100.0
    ).round(2)
    print("\nOrder Status Share (%) by Category:")
    print(cat_status.to_string())

    lost_df = df[df["Order_Status"].isin(["Returned", "Cancelled"])]
    lost_by_status = lost_df.groupby("Order_Status")["Gross_Revenue"].sum().round(2)
    total_lost_gross = round(float(lost_by_status.sum()), 2)
    print("\nGross Revenue Lost to Returns & Cancellations:")
    print(lost_by_status.to_string())
    print(f"Total Lost Gross Revenue: ${total_lost_gross:,.2f}")

    # 8. Delivery Speed vs. Customer Satisfaction
    print("\n=== 8. DELIVERY SPEED VS. CUSTOMER SATISFACTION ===")
    pearson_r = float(df["Delivery_Days"].corr(df["Customer_Rating"]))
    print(f"Pearson Correlation (Delivery_Days vs Customer_Rating): {pearson_r:.4f}")

    delivery_table = (
        df[df["Delivery_Days"].between(0, 7)]
        .groupby("Delivery_Days", as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Mean_Rating=("Customer_Rating", lambda s: round(float(s.mean()), 2)),
        )
    )
    print(delivery_table.to_string(index=False))

    # 9. Discount Tier Elasticity Analysis
    print("\n=== 9. DISCOUNT TIER ELASTICITY ANALYSIS ===")
    completed["Discount_Tier"] = completed["Discount_Pct"].apply(classify_discount_tier)
    tier_table = (
        completed.groupby("Discount_Tier", as_index=False)
        .agg(
            Orders=("Transaction_ID", "count"),
            Avg_Units_Per_Order=("Quantity", lambda s: round(float(s.mean()), 2)),
            Avg_Net_Rev_Per_Order=("Net_Revenue", lambda s: round(float(s.mean()), 2)),
            Total_Net_Revenue=("Net_Revenue", "sum"),
        )
        .set_index("Discount_Tier")
        .reindex(DISCOUNT_TIER_ORDER)
        .reset_index()
    )
    print(tier_table.to_string(index=False))

    # 10. Payment Method Adoption & City Cross-Tabulation
    print("\n=== 10. PAYMENT METHOD ADOPTION & CITY CROSS-TABULATION ===")
    payment_table = (
        completed.groupby("Payment_Method", as_index=False)
        .agg(
            Transactions=("Transaction_ID", "count"),
            Net_Revenue=("Net_Revenue", "sum"),
        )
        .sort_values("Transactions", ascending=False)
        .reset_index(drop=True)
    )
    payment_table["Revenue_Share_Pct"] = (
        payment_table["Net_Revenue"] / net_revenue * 100.0
    ).round(2)
    payment_table["AOV"] = (
        payment_table["Net_Revenue"] / payment_table["Transactions"]
    ).round(2)
    print(payment_table.to_string(index=False))

    city_payment_ctab = (
        pd.crosstab(df["Store_City"], df["Payment_Method"], normalize="index") * 100.0
    ).round(2)
    print("\nPayment Method Share (%) by Store_City:")
    print(city_payment_ctab.to_string())


if __name__ == "__main__":
    main()