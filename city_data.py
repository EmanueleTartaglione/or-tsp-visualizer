"""
European Cities Data for TSP
-----------------------------
Contains city coordinates and a utility to compute the full
distance matrix (Haversine — great-circle distance in km).
"""

import math
import numpy as np

# City positions: (longitude, latitude)
CITY_POSITIONS: dict[str, tuple[float, float]] = {
    "Lisbon":     (-9.14, 38.74),
    "Madrid":     (-3.70, 40.42),
    "Barcelona":  (2.17, 41.39),
    "Paris":      (2.35, 48.86),
    "London":     (-0.12, 51.51),
    "Brussels":   (4.35, 50.85),
    "Amsterdam":  (4.90, 52.37),
    "Berlin":     (13.40, 52.52),
    "Prague":     (14.42, 50.08),
    "Vienna":     (16.37, 48.21),
    "Zurich":     (8.54, 47.38),
    "Milan":      (9.19, 45.46),
    "Rome":       (12.50, 41.90),
    "Munich":     (11.58, 48.14),
    "Warsaw":     (21.01, 52.23),
    "Budapest":   (19.04, 47.50),
    "Copenhagen": (12.57, 55.68),
    "Stockholm":  (18.07, 59.33),
}

CITY_LIST: list[str] = list(CITY_POSITIONS.keys())


def _haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance between two points (km)."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_distance_matrix(cities: list[str]) -> np.ndarray:
    """
    Return an NxN numpy array of pairwise distances (km)
    for the given city subset.
    """
    n = len(cities)
    mat = np.zeros((n, n))
    for i in range(n):
        lon1, lat1 = CITY_POSITIONS[cities[i]]
        for j in range(i + 1, n):
            lon2, lat2 = CITY_POSITIONS[cities[j]]
            d = _haversine(lon1, lat1, lon2, lat2)
            mat[i][j] = d
            mat[j][i] = d
    return mat
