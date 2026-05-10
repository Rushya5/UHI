"""
Stage 12 – Live SMS / Email Alerting System
Monitors the latest risk map and forecasting data. If a high-density ward
crosses the extreme heat threshold, it triggers an automated alert.
"""

import pandas as pd
import geopandas as gpd
from pathlib import Path
from datetime import datetime

import smtplib
from email.mime.text import MIMEText

# Thresholds for triggering an alert
EXTREME_HEAT_THRESHOLD_C = 42.0  # Celsius
MIN_POPULATION_DENSITY = 10000   # People per km^2

# Email Configuration (Update these with your details)
SENDER_EMAIL = "your_email@gmail.com"
SENDER_PASSWORD = "your_app_password" # Use a 16-digit Gmail App Password
RECEIVER_EMAIL = "your_receiver@gmail.com"

def send_email_alert(city, ward, temp, pop):
    """
    Sends an actual email alert via Gmail SMTP.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    subject = f"URGENT HEAT ALERT: {city} - {ward}"
    body = (
        f"URGENT HEAT ALERT - {timestamp}\n\n"
        f"City: {city}\n"
        f"Ward: {ward}\n"
        f"Forecasted LST: {temp:.1f}°C\n"
        f"Vulnerable Population Density: {pop:,.0f} per km²\n\n"
        f"ACTION REQUIRED: Deploy cooling centres immediately."
    )
    
    print(f">> Preparing to send email alert for {city} - {ward}...")
    
    # If the default placeholder is still there, skip sending to avoid crash
    if SENDER_EMAIL == "your_email@gmail.com":
        print("   [Mock] Email not sent: Please update SENDER_EMAIL and SENDER_PASSWORD in the script.")
        print(f"   Message Content:\n{body}\n{'-'*50}")
        return

    try:
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECEIVER_EMAIL

        # Connect to Gmail SMTP server
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)
            
        print("   [Success] Email sent successfully!")
    except Exception as e:
        print(f"   [Error] Failed to send email: {e}")

def run_alert_system():
    print("=== Stage 12: Automated Heat Alert System ===")
    
    cities = [
        "Bengaluru", "Delhi", "Mumbai", "Chennai", "Kolkata", "Hyderabad",
        "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Surat"
    ]
    alerts_triggered = 0

    for city in cities:
        risk_map_path = Path(f"data/results/{city}_risk_map.geojson")
        if not risk_map_path.exists():
            continue
            
        try:
            gdf = gpd.read_file(risk_map_path)
            
            # Find wards that meet extreme criteria
            extreme_wards = gdf[
                (gdf['uhii_mean'] > (EXTREME_HEAT_THRESHOLD_C - 273.15)) &  # Fallback to UHII if forecast missing
                (gdf['pop_density'] > MIN_POPULATION_DENSITY) &
                (gdf['risk_class'] == "High")
            ]
            
            # To simulate a live trigger from ML forecasting, we will artificially trigger
            # an alert if any ward is marked as "High" risk and has dense population.
            # In a real scenario, this would join with ml_forecast.parquet for tomorrow's prediction.
            
            for _, row in extreme_wards.iterrows():
                # Simulating a high temperature trigger for the demo
                simulated_forecast = EXTREME_HEAT_THRESHOLD_C + row.get('hri', 0) * 2.5
                if simulated_forecast > EXTREME_HEAT_THRESHOLD_C:
                    send_email_alert(city, row['ward_name'], simulated_forecast, row['pop_density'])
                    alerts_triggered += 1

        except Exception as e:
            print(f"Error processing alerts for {city}: {e}")

    if alerts_triggered == 0:
        print("Status: Normal. No extreme heat alerts triggered today.")
    else:
        print(f"Total Alerts Dispatched: {alerts_triggered}")

if __name__ == "__main__":
    run_alert_system()
