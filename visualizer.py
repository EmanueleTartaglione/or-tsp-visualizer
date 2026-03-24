"""
TSP Visualization Module
-------------------------
Draws the European cities map with the current tour highlighted,
using matplotlib + NetworkX.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from city_data import CITY_POSITIONS
from tsp_solvers import TSPStep

# Color palette (consistent with the Dijkstra project)
COLORS = {
    "unvisited_node":  "#D4D4D8",
    "visited_node":    "#60A5FA",
    "current_node":    "#F59E0B",
    "start_node":      "#22C55E",
    "tour_node":       "#A855F7",
    "default_edge":    "#E4E4E7",
    "tour_edge":       "#A855F7",
    "highlight_edge":  "#F59E0B",
    "best_edge":       "#22C55E",
    "background":      "#FAFAFA",
    "label_text":      "#18181B",
}


def draw_tsp(
    step: TSPStep | None,
    cities: list[str],
    dist: np.ndarray,
    show_all_edges: bool = False,
    compare_tour: list[int] | None = None,
    compare_distance: float | None = None,
    fig_size: tuple[int, int] = (14, 9),
) -> plt.Figure:
    """
    Draw the TSP state at a given step.

    Parameters
    ----------
    step : TSPStep or None
        Current algorithm snapshot. None shows the base map.
    cities : list[str]
        Ordered list of city names in the current subset.
    dist : np.ndarray
        Distance matrix.
    show_all_edges : bool
        If True, draw faint edges between all city pairs.
    compare_tour : list[int] or None
        If provided, draw a second (comparison) tour in green dashed.
    compare_distance : float or None
        Distance of the comparison tour.
    fig_size : tuple
        Figure dimensions.
    """
    fig, ax = plt.subplots(1, 1, figsize=fig_size)
    fig.set_facecolor(COLORS["background"])
    ax.set_facecolor(COLORS["background"])

    # Positions for selected cities
    pos = {i: CITY_POSITIONS[cities[i]] for i in range(len(cities))}

    tour = step.tour if step else []
    highlight = step.highlight_edge if step else None

    # --- Draw all possible edges (faint) ---
    if show_all_edges:
        for i in range(len(cities)):
            for j in range(i + 1, len(cities)):
                x = [pos[i][0], pos[j][0]]
                y = [pos[i][1], pos[j][1]]
                ax.plot(x, y, color=COLORS["default_edge"], linewidth=0.5, alpha=0.3, zorder=1)

    # --- Draw comparison tour (dashed green) ---
    if compare_tour and len(compare_tour) > 1:
        for k in range(len(compare_tour)):
            i = compare_tour[k]
            j = compare_tour[(k + 1) % len(compare_tour)]
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            ax.plot(x, y, color=COLORS["best_edge"], linewidth=2.0, alpha=0.4,
                    linestyle="--", zorder=2)

    # --- Draw current tour edges ---
    if len(tour) > 1:
        for k in range(len(tour) - 1):
            i, j = tour[k], tour[k + 1]
            is_highlight = highlight and (
                (highlight[0] == i and highlight[1] == j)
                or (highlight[0] == j and highlight[1] == i)
            )
            color = COLORS["highlight_edge"] if is_highlight else COLORS["tour_edge"]
            width = 4.0 if is_highlight else 2.5
            alpha = 1.0 if is_highlight else 0.85

            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            ax.plot(x, y, color=color, linewidth=width, alpha=alpha, zorder=3)

        # Close the loop if tour is complete
        if len(tour) == len(cities):
            i, j = tour[-1], tour[0]
            is_highlight = highlight and (
                (highlight[0] == i and highlight[1] == j)
                or (highlight[0] == j and highlight[1] == i)
            )
            color = COLORS["highlight_edge"] if is_highlight else COLORS["tour_edge"]
            width = 4.0 if is_highlight else 2.5
            x = [pos[i][0], pos[j][0]]
            y = [pos[i][1], pos[j][1]]
            ax.plot(x, y, color=color, linewidth=width, alpha=0.85, zorder=3)

    # --- Draw nodes ---
    tour_set = set(tour)
    for i in range(len(cities)):
        if len(tour) > 0 and i == tour[0]:
            color = COLORS["start_node"]
            size = 180
        elif len(tour) > 1 and i == tour[-1] and len(tour) < len(cities):
            color = COLORS["current_node"]
            size = 160
        elif i in tour_set:
            color = COLORS["tour_node"]
            size = 140
        else:
            color = COLORS["unvisited_node"]
            size = 120

        ax.scatter(
            pos[i][0], pos[i][1], c=color, s=size,
            edgecolors="#52525B", linewidths=1.5, zorder=5,
        )

    # --- City labels ---
    for i in range(len(cities)):
        x, y = pos[i]
        ax.annotate(
            cities[i], (x, y),
            textcoords="offset points", xytext=(0, 12),
            ha="center", fontsize=8, fontweight="bold",
            color=COLORS["label_text"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                      edgecolor="none", alpha=0.7),
            zorder=6,
        )

    # --- Edge distance labels along tour ---
    if len(tour) > 1:
        edges_to_label = list(zip(tour, tour[1:]))
        if len(tour) == len(cities):
            edges_to_label.append((tour[-1], tour[0]))
        for i, j in edges_to_label:
            mx = (pos[i][0] + pos[j][0]) / 2
            my = (pos[i][1] + pos[j][1]) / 2
            d = dist[i][j]
            ax.text(
                mx, my, f"{d:.0f}",
                ha="center", va="center", fontsize=6.5,
                color="#6B7280",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="#D4D4D8", alpha=0.8),
                zorder=4,
            )

    # --- Title ---
    if step:
        ax.set_title(step.action, fontsize=13, fontweight="bold",
                      color="#18181B", pad=15)
    else:
        ax.set_title("Traveling Salesman Problem — European Cities",
                      fontsize=13, fontweight="bold", color="#18181B", pad=15)

    # --- Legend ---
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Patch(facecolor=COLORS["start_node"], edgecolor="#52525B", label="Start city"),
        Patch(facecolor=COLORS["current_node"], edgecolor="#52525B", label="Latest addition"),
        Patch(facecolor=COLORS["tour_node"], edgecolor="#52525B", label="In tour"),
        Line2D([0], [0], color=COLORS["tour_edge"], linewidth=2.5, label="Current tour"),
    ]
    if compare_tour:
        legend_elements.append(
            Line2D([0], [0], color=COLORS["best_edge"], linewidth=2, linestyle="--",
                   label=f"Comparison ({compare_distance:.0f} km)" if compare_distance else "Comparison"),
        )
    if highlight:
        legend_elements.append(
            Line2D([0], [0], color=COLORS["highlight_edge"], linewidth=3, label="Edge being evaluated"),
        )

    ax.legend(handles=legend_elements, loc="lower left", fontsize=8,
              framealpha=0.9, edgecolor="#D4D4D8")

    ax.axis("off")
    fig.tight_layout()
    return fig
