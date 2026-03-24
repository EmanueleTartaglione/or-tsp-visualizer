"""
Traveling Salesman Problem Visualizer — Streamlit App
=====================================================
Interactive visualization of TSP algorithms on a network
of major European cities.  Compare Nearest Neighbor, 2-Opt,
and Exact (brute-force) solvers side-by-side.

Run with: streamlit run app.py
"""

import math
import time

import streamlit as st

from city_data import CITY_LIST, CITY_POSITIONS, compute_distance_matrix
from tsp_solvers import (
    nearest_neighbor,
    two_opt,
    exact_solver,
    tour_distance,
)
from visualizer import draw_tsp

# --- Page config ---
st.set_page_config(
    page_title="TSP Visualizer",
    page_icon="🧳",
    layout="wide",
)

# --- Header ---
st.title("🧳 Traveling Salesman Problem Visualizer")
st.markdown(
    "Watch how different algorithms tackle the classic **Traveling Salesman Problem** "
    "— finding the shortest round-trip visiting every city exactly once."
)

# ──────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────
st.sidebar.header("Settings")

# City selection
selected_cities = st.sidebar.multiselect(
    "Select cities",
    CITY_LIST,
    default=CITY_LIST[:12],   # first 12 by default
    help="Choose 4–18 cities.  Exact solver limited to ≤ 10.",
)

if len(selected_cities) < 4:
    st.sidebar.error("Please select at least 4 cities.")
    st.stop()

# Starting city
start_city = st.sidebar.selectbox(
    "🟢 Starting city",
    sorted(selected_cities),
    index=sorted(selected_cities).index(selected_cities[0]),
)

# Algorithm choice
algo_options = ["Nearest Neighbor", "Nearest Neighbor + 2-Opt"]
if len(selected_cities) <= 10:
    algo_options.append("Exact (brute-force)")
algo_options.append("Compare All")

algorithm = st.sidebar.radio("Algorithm", algo_options, index=0)

show_all_edges = st.sidebar.checkbox("Show all possible edges", value=False)

mode = st.sidebar.radio(
    "Visualization mode",
    ["Step-by-step (animated)", "Final result only"],
    index=0,
)

if mode == "Step-by-step (animated)":
    speed = st.sidebar.slider(
        "Animation speed (sec/step)",
        min_value=0.1,
        max_value=3.0,
        value=0.6,
        step=0.1,
    )

# --- Sidebar explanation ---
st.sidebar.divider()
st.sidebar.header("About TSP")
st.sidebar.markdown("""
The **Traveling Salesman Problem** asks: *given a set of cities,
what is the shortest tour that visits each city exactly once and
returns to the start?*

It's **NP-hard** — no known polynomial-time exact algorithm exists.

**Algorithms shown:**
- **Nearest Neighbor** — greedy, always visit the closest unvisited city. Fast but often sub-optimal.
- **2-Opt** — improve a tour by reversing sub-segments. A powerful local search heuristic.
- **Exact** — try every permutation. Guarantees the optimum but only feasible for ≤ 10 cities.

**Complexity:**
| Method | Time |
|---|---|
| Nearest Neighbor | O(n²) |
| 2-Opt | O(n² × iterations) |
| Exact | O(n!) |
""")

# ──────────────────────────────────────────────────────────
# Prepare data
# ──────────────────────────────────────────────────────────
cities = list(selected_cities)  # maintain order
start_idx = cities.index(start_city)
dist = compute_distance_matrix(cities)


def run_and_display(algo_name: str, steps, tour, distance, compare_tour=None, compare_dist=None):
    """Run the animation or show final result for one algorithm."""
    if mode == "Final result only":
        st.subheader(f"{algo_name} — Final Result")
        col1, col2, col3 = st.columns(3)
        col1.metric("Tour Distance", f"{distance:,.0f} km")
        col2.metric("Cities", len(cities))
        col3.metric("Algorithm Steps", len(steps))

        route_names = [cities[i] for i in tour] + [cities[tour[0]]]
        st.markdown(f"**Route:** {' → '.join(route_names)}")

        fig = draw_tsp(
            step=steps[-1],
            cities=cities,
            dist=dist,
            show_all_edges=show_all_edges,
            compare_tour=compare_tour,
            compare_distance=compare_dist,
        )
        st.pyplot(fig)
    else:
        st.subheader(f"{algo_name} — Step-by-Step")
        progress_bar = st.progress(0)
        status_text = st.empty()
        info_col1, info_col2 = st.columns(2)
        step_counter = info_col1.empty()
        dist_display = info_col2.empty()
        graph_placeholder = st.empty()

        for i, step in enumerate(steps):
            progress = (i + 1) / len(steps)
            progress_bar.progress(progress)
            status_text.markdown(f"**Step {i + 1}/{len(steps)}:** {step.action}")
            step_counter.metric("Step", f"{i + 1} / {len(steps)}")
            dist_display.metric("Current Distance", f"{step.total_distance:,.0f} km")

            fig = draw_tsp(
                step=step,
                cities=cities,
                dist=dist,
                show_all_edges=show_all_edges,
                compare_tour=compare_tour,
                compare_distance=compare_dist,
            )
            graph_placeholder.pyplot(fig)
            time.sleep(speed)

        status_text.markdown(f"**✅ Done!** Tour distance: **{distance:,.0f} km**")
        st.balloons()

        route_names = [cities[i] for i in tour] + [cities[tour[0]]]
        st.markdown(f"### Route: {' → '.join(route_names)}")


# ──────────────────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────────────────

def run_all():
    """Execute the selected algorithm(s) and display results."""

    if algorithm == "Nearest Neighbor":
        tour, distance, steps = nearest_neighbor(dist, cities, start_idx)
        run_and_display("Nearest Neighbor", steps, tour, distance)

    elif algorithm == "Nearest Neighbor + 2-Opt":
        nn_tour, nn_dist, nn_steps = nearest_neighbor(dist, cities, start_idx)
        opt_tour, opt_dist, opt_steps = two_opt(dist, cities, nn_tour)
        run_and_display("Nearest Neighbor", nn_steps, nn_tour, nn_dist)
        st.divider()
        run_and_display("2-Opt Improvement", opt_steps, opt_tour, opt_dist,
                        compare_tour=nn_tour, compare_dist=nn_dist)
        improvement = nn_dist - opt_dist
        pct = (improvement / nn_dist) * 100
        st.success(f"2-Opt improved the tour by **{improvement:,.0f} km ({pct:.1f}%)**")

    elif algorithm == "Exact (brute-force)":
        exact_tour, exact_dist, exact_steps = exact_solver(dist, cities)
        run_and_display("Exact (Brute-Force)", exact_steps, exact_tour, exact_dist)

    elif algorithm == "Compare All":
        # Run all algorithms
        nn_tour, nn_dist, nn_steps = nearest_neighbor(dist, cities, start_idx)
        opt_tour, opt_dist, opt_steps = two_opt(dist, cities, nn_tour)

        has_exact = len(cities) <= 10
        if has_exact:
            exact_tour, exact_dist, exact_steps = exact_solver(dist, cities)

        # Comparison table
        st.subheader("Algorithm Comparison")
        comp_data = {
            "Algorithm": ["Nearest Neighbor", "NN + 2-Opt"],
            "Distance (km)": [f"{nn_dist:,.0f}", f"{opt_dist:,.0f}"],
            "Steps": [len(nn_steps), len(nn_steps) + len(opt_steps)],
        }
        if has_exact:
            comp_data["Algorithm"].append("Exact (Optimal)")
            comp_data["Distance (km)"].append(f"{exact_dist:,.0f}")
            comp_data["Steps"].append(len(exact_steps))

        st.table(comp_data)

        # Show best heuristic vs exact
        if has_exact:
            gap = ((opt_dist - exact_dist) / exact_dist) * 100
            st.info(f"**Optimality gap:** 2-Opt tour is **{gap:.1f}%** longer than the exact optimum.")

        # Display side-by-side final results
        st.divider()

        if mode == "Final result only":
            cols = st.columns(2 if not has_exact else 3)
            for col, (name, tour, distance) in zip(
                cols,
                [
                    ("Nearest Neighbor", nn_tour, nn_dist),
                    ("NN + 2-Opt", opt_tour, opt_dist),
                ]
                + ([("Exact", exact_tour, exact_dist)] if has_exact else []),
            ):
                with col:
                    st.markdown(f"**{name}** — {distance:,.0f} km")
                    fig = draw_tsp(
                        step=TSPStep(tour=tour, total_distance=distance, action=f"{name}: {distance:,.0f} km"),
                        cities=cities,
                        dist=dist,
                        show_all_edges=show_all_edges,
                    )
                    st.pyplot(fig)
        else:
            run_and_display("Nearest Neighbor", nn_steps, nn_tour, nn_dist)
            st.divider()
            run_and_display("2-Opt Improvement", opt_steps, opt_tour, opt_dist,
                            compare_tour=nn_tour, compare_dist=nn_dist)
            if has_exact:
                st.divider()
                run_and_display("Exact (Optimal)", exact_steps, exact_tour, exact_dist,
                                compare_tour=opt_tour, compare_dist=opt_dist)


# Run button or auto-run
if mode == "Step-by-step (animated)":
    graph_placeholder = st.empty()

    # Show base map
    fig = draw_tsp(
        step=None,
        cities=cities,
        dist=dist,
        show_all_edges=show_all_edges,
    )
    graph_placeholder.pyplot(fig)

    if st.sidebar.button("▶️ Run Algorithm", type="primary", use_container_width=True):
        graph_placeholder.empty()
        run_all()
    else:
        st.info("👆 Click **Run Algorithm** in the sidebar to start the visualization.")
else:
    run_all()
