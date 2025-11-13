import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score


# -------------------------------
# 🔹 Triangular Fuzzy Membership
# -------------------------------
def triangular(x, a, b, c):
    """
    Triangular fuzzy membership function.
    x: input values
    a, b, c: triangle parameters (a <= b <= c)
    """
    x = np.array(x)
    return np.maximum(0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))


# -------------------------------
# 🔹 Clustering Function
# -------------------------------
def cluster_places(places, n_clusters=5):
    """
    Cluster tourism places using KMeans based on key numerical attributes.
    Returns clustered DataFrame and silhouette score.
    """
    print("Performing KMeans clustering on places...")

    # Select and normalize relevant numerical features
    features = ['rating', 'distance_km', 'entry_fee']
    X = places[features].copy().astype(float)

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit KMeans
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(X_scaled)

    places['cluster'] = km.labels_

    # Compute Silhouette Score
    sil_score = silhouette_score(X_scaled, km.labels_)
    print(f" Clustering done. Silhouette Score = {sil_score:.4f}")

    # Cluster summary
    cluster_summary = (
        places.groupby('cluster')[features + ['rating', 'distance_km', 'entry_fee']]
        .mean()
        .round(2)
    )
    print("\nCluster Summary (mean values):")
    print(cluster_summary)

    return places, sil_score


# -------------------------------
# 🔹 Fuzzy Membership Computation
# -------------------------------
def compute_fuzzy_memberships(places):
    """
    Compute fuzzy memberships for tourism-related attributes.
    Examples:
    - 'popular_m': how popular (based on rating)
    - 'near_m': how close to city center (based on distance)
    - 'affordable_m': based on entry fee
    """
    print("\nComputing fuzzy memberships...")

    places['popular_m'] = triangular(places['rating'], 2.5, 3.5, 5.0)
    places['near_m'] = triangular(places['distance_km'], 0.0, 5.0, 25.0)
    places['affordable_m'] = triangular(places['entry_fee'], 0.0, 5.0, 20.0)

    # Normalize fuzzy values (optional safety)
    for col in ['popular_m', 'near_m', 'affordable_m']:
        places[col] = np.clip(places[col], 0, 1)

    print(" Fuzzy memberships computed.")
    return places


# -------------------------------
# 🔹 Main Pipeline
# -------------------------------
if __name__ == '__main__':
    places_path = 'data/synthetic/places.csv'
    output_path = 'data/synthetic/places_clustered.csv'

    print("Loading places dataset...")
    places = pd.read_csv(places_path)

    # Perform clustering
    places, sil = cluster_places(places, n_clusters=5)

    # Compute fuzzy sets
    places = compute_fuzzy_memberships(places)

    # Save results
    places.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")
    print(f"Clustering completed with Silhouette Score = {sil:.4f}")
