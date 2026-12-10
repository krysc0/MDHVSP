# Reduction Methods to Solve the Multi-Depot Heterogeneous Bus Scheduling Problem

## Overview
Public transit agencies are electrifying their fleets according to legislative mandates. In the meantime their fleets will be heterogeneous; made up of diesel, natural gas, hybrid-electric and battery-electric buses of varying capacities. This project is focused on solving the vehicle scheduling problem on a large heterogenous fleet of buses, using real gtfs data from NJ Transit as a case study. NJ transit has an extensive bus network that spans, not only the entire state of New Jersey, but also reaches into Manhattan and Orange County in New York and Philadelphia and Northampton County in Pennsylvania. A heuristic is adapted to reduce the number of possible deadhead arcs in the time space network. Space decomposition and time decomposition further reduce the problem before solving with a MIP. I use a greedy heuristic to provide the Gurobi model with a warm-start solution.

## Built With
- **Python 3.14**
- **Gurobi**: formulates and solves the scheduling model as a mixed-integer program
- **networkx**: used for community detection in spatial decomposition
- **pandas + pyarrow**: data loading and preprocessing, with Parquet for fast I/O
- **numpy**: numerical work and matrix operations
- **scikit-learn** : nearest neighbors and haversine distances between latitude/longitude points
- **plotly**: interactive charts and network plots, exported as standalone HTML
- **pillow**: image processing for static image exports

## Data Analysis
### Preparing the gtfs static data
- Determined in data exploration that route type 0 represents light rail routes "River LINE", "Hudson Bergen Light Rail" and "Newark Light Rail". In [`filter_gtfs_data.py`](src/filter_gtfs_data.py) I use masks to remove light rail routes, trips and stops from the data.
- To create three disjoint datasets for analysis representing weekday, saturday and sunday trips I mapped service ID strings to integers based on the ending of their service ID string. This resulted in service id mappings including:
    | Service ID ending (lower)  | Service ID |
    | -------- | ------- |
    | weekday AND mtwh AND tw| 0  |
    | weekday AND mtwh                                       | 1                   |
    | weekday AND f| 2    | 
    | saturday  | 3   |
    | sunday | 4  |
     | &vellip;                            | &vellip;           |

- In [`filter_gtfs_data.py`](src/filter_gtfs_data.py) used Ball Tree with the haversine metric to find bus stops within a set distance of bus terminals, where charging stations were assumed to be. The result is a list of stop IDs where charging could reasonably happen.