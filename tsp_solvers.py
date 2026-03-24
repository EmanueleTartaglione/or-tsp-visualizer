"""
TSP Solvers — implemented from scratch
---------------------------------------
Three approaches with step-by-step recording:
  1. Nearest Neighbor heuristic
  2. 2-Opt local improvement
  3. Exact (brute-force / branch-and-bound for small instances)

Each solver yields TSPStep snapshots so the UI can animate progress.
"""

from __future__ import annotations
import itertools
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TSPStep:
    """Snapshot of the tour at one point in the algorithm."""
    tour: list[int]               # current (possibly partial) tour as city indices
    total_distance: float         # distance of the current tour
    action: str                   # human-readable description
    highlight_edge: tuple[int, int] | None = None   # edge being evaluated
    is_improvement: bool = False  # did this step improve the tour?


def tour_distance(tour: list[int], dist: np.ndarray) -> float:
    """Total round-trip distance of a tour."""
    total = 0.0
    for i in range(len(tour)):
        total += dist[tour[i]][tour[(i + 1) % len(tour)]]
    return total


# ─── Nearest Neighbor ───────────────────────────────────────────────

def nearest_neighbor(
    dist: np.ndarray,
    city_names: list[str],
    start_idx: int = 0,
) -> tuple[list[int], float, list[TSPStep]]:
    """
    Greedy nearest-neighbor heuristic.
    Always travel to the closest unvisited city.
    """
    n = dist.shape[0]
    visited = {start_idx}
    tour = [start_idx]
    steps: list[TSPStep] = []
    total = 0.0

    steps.append(TSPStep(
        tour=list(tour),
        total_distance=0.0,
        action=f"Start at {city_names[start_idx]}",
    ))

    while len(tour) < n:
        current = tour[-1]
        best_next = -1
        best_dist = float("inf")

        for j in range(n):
            if j not in visited and dist[current][j] < best_dist:
                best_next = j
                best_dist = dist[current][j]

        visited.add(best_next)
        tour.append(best_next)
        total += best_dist

        steps.append(TSPStep(
            tour=list(tour),
            total_distance=total,
            action=f"Go to {city_names[best_next]} (+{best_dist:.0f} km)",
            highlight_edge=(current, best_next),
        ))

    # Close the loop
    return_dist = dist[tour[-1]][tour[0]]
    total += return_dist
    steps.append(TSPStep(
        tour=list(tour),
        total_distance=total,
        action=f"Return to {city_names[tour[0]]} (+{return_dist:.0f} km) — Tour complete!",
        highlight_edge=(tour[-1], tour[0]),
    ))

    return tour, total, steps


# ─── 2-Opt Improvement ─────────────────────────────────────────────

def two_opt(
    dist: np.ndarray,
    city_names: list[str],
    initial_tour: list[int],
    max_iterations: int = 200,
) -> tuple[list[int], float, list[TSPStep]]:
    """
    2-Opt local search: repeatedly reverse sub-tours to reduce distance.
    Starts from a given initial tour.
    """
    tour = list(initial_tour)
    n = len(tour)
    best_distance = tour_distance(tour, dist)
    steps: list[TSPStep] = []

    steps.append(TSPStep(
        tour=list(tour),
        total_distance=best_distance,
        action=f"2-Opt starting tour: {best_distance:.0f} km",
    ))

    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                # Cost of removing edges (i-1, i) and (j, j+1)
                # and adding edges (i-1, j) and (i, j+1)
                a, b = tour[i - 1], tour[i]
                c, d = tour[j], tour[(j + 1) % n]

                old_cost = dist[a][b] + dist[c][d]
                new_cost = dist[a][c] + dist[b][d]

                if new_cost < old_cost - 1e-10:
                    # Reverse the segment between i and j
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    improvement = old_cost - new_cost
                    best_distance -= improvement
                    improved = True
                    iteration += 1

                    steps.append(TSPStep(
                        tour=list(tour),
                        total_distance=best_distance,
                        action=f"Swap edges at {city_names[a]}-{city_names[b]} ↔ "
                               f"{city_names[c]}-{city_names[d]} → saved {improvement:.0f} km",
                        highlight_edge=(a, c),
                        is_improvement=True,
                    ))

                    if iteration >= max_iterations:
                        break
            if iteration >= max_iterations:
                break

    steps.append(TSPStep(
        tour=list(tour),
        total_distance=best_distance,
        action=f"2-Opt complete: {best_distance:.0f} km ({iteration} improvements)",
    ))

    return tour, best_distance, steps


# ─── Exact Solver (brute-force, ≤ 10 cities) ───────────────────────

def exact_solver(
    dist: np.ndarray,
    city_names: list[str],
) -> tuple[list[int], float, list[TSPStep]]:
    """
    Brute-force exact solution. Only practical for ≤ 10 cities.
    Records the best tour found so far at each check.
    """
    n = dist.shape[0]
    best_tour: list[int] = []
    best_distance = float("inf")
    steps: list[TSPStep] = []
    checked = 0
    total_perms = math.factorial(n - 1)

    # Fix city 0 to break symmetry, permute the rest
    others = list(range(1, n))
    record_interval = max(1, total_perms // 50)  # ~50 steps for animation

    steps.append(TSPStep(
        tour=[],
        total_distance=float("inf"),
        action=f"Exact search: evaluating {total_perms:,} tours for {n} cities",
    ))

    for perm in itertools.permutations(others):
        tour = [0] + list(perm)
        d = tour_distance(tour, dist)
        checked += 1

        if d < best_distance:
            best_distance = d
            best_tour = list(tour)
            steps.append(TSPStep(
                tour=list(best_tour),
                total_distance=best_distance,
                action=f"New best: {best_distance:.0f} km (checked {checked:,}/{total_perms:,})",
                is_improvement=True,
            ))
        elif checked % record_interval == 0:
            steps.append(TSPStep(
                tour=list(best_tour),
                total_distance=best_distance,
                action=f"Searching... {checked:,}/{total_perms:,} checked — best: {best_distance:.0f} km",
            ))

    steps.append(TSPStep(
        tour=list(best_tour),
        total_distance=best_distance,
        action=f"Optimal tour found: {best_distance:.0f} km ({total_perms:,} tours evaluated)",
    ))

    return best_tour, best_distance, steps
