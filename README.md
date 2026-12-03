# Reduction Methods to Solve the Multi-Depot Heterogeneous Bus Scheduling Problem

## Overview
Public transit agencies are electrifying their fleets according to legislative mandates. In the meantime their fleets will be heterogeneous; made up of diesel, natural gas, hybrid-electric and battery-electric buses of varying capacities. This project is focused on solving the vehicle scheduling problem on a large heterogenous fleet of buses, using real gtfs data from NJ Transit as a case study. NJ transit has an extensive bus network that spans, not only the entire state of New Jersey, but also reaches into Manhattan and Orange County in New York and Philadelphia and Northampton County in Pennsylvania. A heuristic is adapted to reduce the number of possible deadhead arcs in the time space network. Space decomposition and time decomposition further reduce the problem before solving with a MIP. I use a greedy heuristic to provide the Gurobi model with a warm-start solution.

## Built With
- **Python 3.15**
- **Gurobi**: formulates and solves the scheduling model as a mixed-integer program
- **networkx**: used for community detection in spatial decomposition
- **pandas + pyarrow**: data loading and preprocessing, with Parquet for fast I/O
- **numpy**: numerical work and matrix operations

## Visualization
- **plotly**: interactive charts and network plots, exported as standalone HTML
- **pillow**: image processing for static image exports
