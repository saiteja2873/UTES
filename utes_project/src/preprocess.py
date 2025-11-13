import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def load_data(base='data/synthetic'):
    """Load generated synthetic datasets."""
    places_path = os.path.join(base, 'places.csv')
    users_path = os.path.join(base, 'users.csv')
    interactions_path = os.path.join(base, 'interactions.csv')

    print("Loading synthetic datasets...")
    places = pd.read_csv(places_path)
    users = pd.read_csv(users_path)
    interactions = pd.read_csv(interactions_path, parse_dates=['date'])

    print(f"Loaded {len(places)} places, {len(users)} users, {len(interactions)} interactions.")
    return places, users, interactions


def build_daily_series(interactions, places):
    """Aggregate daily visits per place and create a complete time grid."""
    print("Building daily time series...")

    # Aggregate daily visits per place
    df = interactions.groupby(['date', 'place_id']).size().reset_index(name='visits')

    # Create full date × place grid
    all_dates = pd.date_range(interactions['date'].min(), interactions['date'].max())
    place_ids = places['place_id'].unique()
    grid = pd.MultiIndex.from_product([all_dates, place_ids], names=['date', 'place_id']).to_frame(index=False)

    # Merge to fill missing values
    merged = grid.merge(df, on=['date', 'place_id'], how='left').fillna(0)

    # Add simple temporal features
    merged['dayofweek'] = merged['date'].dt.dayofweek
    merged['is_weekend'] = merged['dayofweek'].isin([5, 6]).astype(int)
    merged['month'] = merged['date'].dt.month
    merged['day'] = merged['date'].dt.day

    print(f"Time series built: {merged.shape[0]} rows, {merged['date'].nunique()} days.")
    return merged


def merge_place_features(series, places):
    """Combine daily series with static place attributes and normalize features."""
    print("Merging place features...")

    df = series.merge(places, on='place_id', how='left')

    # Handle missing numeric values
    num_cols = ['rating', 'distance_km', 'entry_fee']
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    # One-hot encode categorical features
    cat_cols = []
    if 'category' in df.columns:
        cat_cols.append('category')
    if 'popularity_type' in df.columns:
        cat_cols.append('popularity_type')

    if cat_cols:
        enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoded = enc.fit_transform(df[cat_cols])
        encoded_cols = enc.get_feature_names_out(cat_cols)
        df_encoded = pd.DataFrame(encoded, columns=encoded_cols)
        df = pd.concat([df.reset_index(drop=True), df_encoded], axis=1)
        print(f"Encoded categorical columns: {', '.join(cat_cols)}")

    # Normalize continuous columns
    scaler = MinMaxScaler()
    norm_cols = [c for c in ['rating', 'distance_km', 'entry_fee'] if c in df.columns]
    df[[f"{c}_norm" for c in norm_cols]] = scaler.fit_transform(df[norm_cols])

    print("Features merged, encoded, and normalized.")
    return df


def add_cyclical_features(df):
    """Add cyclical encodings for month/day-of-week to capture periodicity."""
    print("Adding cyclical seasonal features...")
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
    df['sin_dayofweek'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['cos_dayofweek'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    return df


def preprocess_pipeline(base='data/synthetic'):
    """Run full preprocessing pipeline."""
    places, users, interactions = load_data(base)
    daily_series = build_daily_series(interactions, places)
    merged = merge_place_features(daily_series, places)
    merged = add_cyclical_features(merged)

    # Sort final dataset by date/place for model input
    merged = merged.sort_values(['place_id', 'date']).reset_index(drop=True)

    # Output file
    output_path = os.path.join(base, 'daily_series.csv')
    merged.to_csv(output_path, index=False)
    print(f"\nPreprocessing complete! Saved to: {output_path}")
    print(f"Final shape: {merged.shape[0]} rows × {merged.shape[1]} columns")

    return merged


if __name__ == '__main__':
    preprocess_pipeline()
