import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

RNG = np.random.default_rng(42)


def generate_places(n_places=100):
    """Generate synthetic places with diverse categories and popularity patterns."""
    categories = ['culture', 'nature', 'adventure', 'shopping', 'food']
    popularity_types = ['steady', 'seasonal', 'spiky', 'weekend']
    places = []

    for i in range(n_places):
        places.append({
            'place_id': i,
            'name': f'Place_{i}',
            'category': RNG.choice(categories),
            'popularity_type': RNG.choice(popularity_types, p=[0.3, 0.3, 0.2, 0.2]),
            'rating': round(RNG.uniform(2.5, 5.0), 2),
            'distance_km': round(RNG.uniform(0.1, 25.0), 2),
            'entry_fee': round(RNG.uniform(0, 20.0), 2)
        })
    return pd.DataFrame(places)


def generate_users(n_users=500):
    """Generate synthetic users with varying travel styles."""
    user_types = ['solo', 'family', 'couple', 'group']
    users = []
    for u in range(n_users):
        users.append({
            'user_id': u,
            'age': int(RNG.integers(18, 70)),
            'type': RNG.choice(user_types, p=[0.3, 0.25, 0.25, 0.2]),
            'budget_level': RNG.choice(['low', 'medium', 'high'], p=[0.4, 0.4, 0.2])
        })
    return pd.DataFrame(users)


def generate_interactions(places, users, start_date='2022-10-01', days=180):
    """Generate realistic daily interactions (visits) for each place."""
    start = datetime.fromisoformat(start_date)
    records = []

    # Holiday peaks (simulate festivals, etc.)
    holiday_offsets = RNG.choice(range(days), size=10, replace=False)
    holiday_dates = {start + timedelta(days=int(d)) for d in holiday_offsets}

    for d in range(days):
        date = start + timedelta(days=d)
        weekday = date.weekday()
        season = 1.0 + 0.4 * np.sin(2 * np.pi * (d / 60))  # seasonal wave (60-day cycle)
        weather_factor = 1.0 - 0.3 * RNG.random() if RNG.random() < 0.15 else 1.0  # random bad weather
        holiday_boost = 1.8 if date in holiday_dates else 1.0
        weekend_boost = 1.5 if weekday in (5, 6) else 1.0

        for _, place in places.sample(frac=0.4, replace=False).iterrows():
            # Base visitors depend on rating, distance, and entry fee
            base = (place.rating - 2.0) * 15 * np.exp(-place.distance_km / 20)
            base *= 1.0 - (place.entry_fee / 40.0)

            # Modify based on popularity type
            if place.popularity_type == 'steady':
                multiplier = 1.0
            elif place.popularity_type == 'seasonal':
                multiplier = 1.0 + 0.5 * np.sin(2 * np.pi * (d / 45))
            elif place.popularity_type == 'spiky':
                multiplier = 1.0 + 2.0 * RNG.random() if RNG.random() < 0.1 else 1.0
            elif place.popularity_type == 'weekend':
                multiplier = 1.5 if weekday in (5, 6) else 0.8
            else:
                multiplier = 1.0

            visits = RNG.poisson(max(1, base * season * weekend_boost * holiday_boost * weather_factor * multiplier))

            # Randomly choose users
            if visits > 0:
                visitors = RNG.choice(users['user_id'], size=min(visits, len(users)), replace=False)
                for uid in visitors:
                    records.append({
                        'date': date.strftime('%Y-%m-%d'),
                        'user_id': int(uid),
                        'place_id': int(place.place_id),
                        'rating': float(round(max(1.0, min(5.0, RNG.normal(place.rating, 0.6))), 1))
                    })

    return pd.DataFrame(records)


if __name__ == '__main__':
    places = generate_places(100)
    users = generate_users(500)
    interactions = generate_interactions(places, users, start_date='2022-10-01', days=180)

    os.makedirs('data/synthetic', exist_ok=True)
    places.to_csv('data/synthetic/places.csv', index=False)
    users.to_csv('data/synthetic/users.csv', index=False)
    interactions.to_csv('data/synthetic/interactions.csv', index=False)

    print('Enhanced synthetic data generated: places, users, interactions')
