# 🧳 Traveling Salesman Problem Visualizer

Interactive visualization of TSP algorithms on a network of major European cities, built with Python and Streamlit.

## Overview

The **Traveling Salesman Problem (TSP)** asks: *given a set of cities, what is the shortest round-trip that visits every city exactly once?* This project implements three solving approaches **from scratch** and lets you watch them work step by step.

## Algorithms

| Algorithm | Type | Complexity | Quality |
|---|---|---|---|
| **Nearest Neighbor** | Greedy heuristic | O(n²) | Fast but often 20-30% from optimal |
| **2-Opt** | Local search | O(n² × iter) | Significant improvement over NN |
| **Exact (Brute-Force)** | Exhaustive | O(n!) | Guaranteed optimal (≤ 10 cities) |

## Features

- Step-by-step animated visualization of each algorithm
- Side-by-side algorithm comparison with optimality gap
- Selectable subset of 18 European cities (4–18)
- Haversine (great-circle) distances for accuracy
- Interactive controls: speed, starting city, edge display

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack

- **Python** — core algorithms implemented from scratch
- **Streamlit** — interactive web UI
- **matplotlib** — graph visualization
- **NumPy** — distance matrix computation

## Project Structure

```
├── app.py            # Streamlit application
├── city_data.py      # City coordinates & distance matrix
├── tsp_solvers.py    # NN, 2-Opt, Exact solvers (from scratch)
├── visualizer.py     # matplotlib graph drawing
├── requirements.txt
└── README.md
```
