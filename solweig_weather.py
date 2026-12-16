"""Fetch Open-Meteo historical estimates for one local hour, using the standard library."""
from datetime import datetime, timedelta, timezone
import json
from math import isfinite
from urllib.parse import urlencode
from urllib.request import urlopen

def fetch_weather(when, latitude=42.09, longitude=-75.97, utc_offset=-4):
    """Pass naive local time and matching SOLWEIG offset (-4 EDT, -5 EST)."""
    if when.tzinfo is not None or when.minute or when.second or when.microsecond:
        raise ValueError("Use a naive local datetime on the hour and set utc_offset.")
    utc = when.replace(tzinfo=timezone(timedelta(hours=utc_offset))).astimezone(timezone.utc)
    day = utc.date().isoformat()
    fields = dict(ta="temperature_2m", rh="relative_humidity_2m", ws="wind_speed_10m",
                  global_rad="shortwave_radiation_instant")
    query = urlencode(dict(latitude=latitude, longitude=longitude, start_date=day, end_date=day,
                           hourly=",".join([*fields.values(), "shortwave_radiation"]),
                           wind_speed_unit="ms", timezone="UTC"), safe=",")
    url = "https://archive-api.open-meteo.com/v1/archive?" + query
    with urlopen(url, timeout=45) as response:
        hourly = json.load(response)["hourly"]
    i = hourly["time"].index(utc.strftime("%Y-%m-%dT%H:%M"))
    values = {key: hourly[field][i] for key, field in fields.items()}
    if any(x is None or not isfinite(x) for x in values.values()):
        raise ValueError(f"Missing weather at {utc.isoformat()} from {url}")
    print("Open-Meteo historical estimates", utc.isoformat(), values)
    print(url)
    return dict(datetime=when, **values)

if __name__ == "__main__":
    fetch_weather(datetime(2024, 6, 19, 15))
