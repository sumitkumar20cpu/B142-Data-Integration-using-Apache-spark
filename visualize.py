"""Create local business charts from the exported summary tables."""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def read_summary(root, name):
    files = sorted((Path(root) / name).glob("part-*.csv"))
    if not files:
        raise FileNotFoundError("Missing SQL summary: " + name)
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def save_chart(root, name, title, xlabel, ylabel):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(Path(root) / (name + ".png"), dpi=150)
    plt.close()


def create_charts(config):
    summaries = config["paths"]["summaries"]
    charts = config["paths"]["charts"]
    Path(charts).mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    hourly = read_summary(summaries, "hourly_demand").sort_values("pickup_hour")
    plt.figure(figsize=(9, 4))
    plt.plot(hourly["pickup_hour"], hourly["trips"], marker="o")
    plt.xticks(range(24))
    save_chart(charts, "hourly_demand", "Trips by pickup hour", "Hour", "Trips")

    weekend = read_summary(summaries, "weekday_weekend")
    plt.figure(figsize=(9, 4))
    sns.lineplot(data=weekend, x="pickup_hour", y="trips", hue="day_type", marker="o")
    save_chart(charts, "weekday_weekend", "Weekday and weekend demand", "Hour", "Total trips")

    # Include both borough and zone names to disambiguate repeated zone labels.
    origins = read_summary(summaries, "top_pickup_zones").nlargest(10, "trips")
    origins["location"] = origins["pickup_borough"] + " - " + origins["pickup_zone"]
    plt.figure(figsize=(10, 6))
    sns.barplot(data=origins, y="location", x="trips", color="steelblue")
    save_chart(charts, "pickup_demand", "Most frequent pickup zones", "Trips", "Origin")

    destinations = read_summary(summaries, "top_dropoff_zones").nlargest(10, "trips")
    destinations["location"] = destinations["dropoff_borough"] + " - " + destinations["dropoff_zone"]
    plt.figure(figsize=(10, 6))
    sns.barplot(data=destinations, y="location", x="trips", color="teal")
    save_chart(charts, "destination_demand", "Most visited destination zones", "Trips", "Destination")

    payment = read_summary(summaries, "payment_methods")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=payment, x="payment_method", y="share_percent", color="steelblue")
    plt.xticks(rotation=20)
    save_chart(charts, "payment_share", "Share of recorded payment methods", "Payment method", "Trips (%)")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=payment, x="payment_method", y="recorded_tip_percent", color="teal")
    plt.xticks(rotation=20)
    save_chart(charts, "recorded_tips", "Recorded average tip percentage", "Payment method", "Tip (% of fare)")

    # A pie chart uses the aggregate payment counts; labels use the exact
    # observed share, including unknown codes if they occur in the data.
    plt.figure(figsize=(7, 6))
    plt.pie(payment["trips"], labels=payment["payment_method"], autopct="%1.1f%%",
            startangle=90)
    save_chart(charts, "payment_pie", "Payment-method distribution", "", "")

    histogram = read_summary(summaries, "distance_histogram")
    frequency = histogram.set_index("lower_mile")["trips"].reindex(range(21), fill_value=0)
    plt.figure(figsize=(10, 4))
    plt.bar(frequency.index, frequency.values, width=0.95, color="steelblue")
    plt.xticks(range(21), [str(i) for i in range(20)] + ["20+"], rotation=45)
    save_chart(charts, "distance_histogram", "Trip distance histogram (20+ overflow)",
               "Lower distance bin (miles)", "Trips")

    fares = read_summary(summaries, "average_fare_borough")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=fares, x="average_fare", y="pickup_borough", color="steelblue")
    save_chart(charts, "average_fare_borough", "Average fare by pickup borough", "Fare (USD)", "Borough")

    passengers = read_summary(summaries, "passenger_distribution")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=passengers, x="passengers", y="trips", color="teal")
    save_chart(charts, "passenger_distribution", "Recorded passenger counts", "Passengers", "Trips")
    distance = read_summary(summaries, "distance_fare").sort_values("distance_miles")
    plt.figure(figsize=(8, 4))
    plt.plot(distance["distance_miles"], distance["average_fare"], marker="o")
    save_chart(charts, "distance_fare", "Distance versus mean fare", "Distance bin (miles)", "Mean fare (USD)")

    daily = read_summary(summaries, "daily_demand")
    daily["trip_date"] = pd.to_datetime(daily["trip_date"])
    daily = daily.sort_values("trip_date")
    plt.figure(figsize=(10, 4))
    plt.plot(daily["trip_date"], daily["trips"])
    plt.xticks(rotation=30)
    save_chart(charts, "daily_demand", "Daily trip demand", "Date", "Trips")

    borough = read_summary(summaries, "borough_demand")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=borough, y="pickup_borough", x="trips", color="teal")
    save_chart(charts, "borough_demand", "Demand across origin boroughs", "Trips", "Borough")
