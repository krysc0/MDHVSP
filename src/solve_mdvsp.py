"""Decompose data so that thousands of trips are reduced for solving."""
import argparse
from collections import defaultdict
from datetime import datetime
import getpass
import json
#------------------
import gurobipy as gp
from gurobipy import GRB
import pandas as pd
from pathlib import Path
from rich.progress import (
    Progress,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)
#------------------------
from Code.prepare_data import parameters
from subproblem import sub_parameters

def run(data_root: Path, service_id: int, partition: int, 
        time_horizon: int = 60):
    r"""Solve the time decomposition.
    
    Parameters
    ----------
    data_door: Path
        /{transit_agency}_data
    """
    problem_set_root, datasets = load_subparameters(data_root,
                                             service_id,
                                             partition,
                                             time_horizon)
    performance_results = iterate(problem_set_root, datasets)
    summarize_experiments(problem_set_root, performance_results)

    return 0

# ============================================================
# %% Get Data
# ============================================================
def load_subparameters(data_root: Path, service_id: int, partition: int,
                       time_horizon: int)->tuple[Path, list[sub_parameters]]:
    """Load the subproblem dataset.
    
    Parameters
    ----------
    data_root: Path
        /{transit_agency}_data
    service_id: int
        The service_id of the dataset in [1, 5, 6]
    time_horizon: int
        The number of timesteps in each subproblem. Must be a divisor of
        the total number of timesteps in the dataset.
    
    Returns
    -------
    subproblem_root: Path
        /{transit_agency}_data/{service_id}
    datasets: list[sub_parameters]
        List of sub_parameters objects, one for each subproblem
    """
    problem_set_root = data_root / 'vsp_data'/ f'{service_id}'
    metadata_path = problem_set_root / 'metadata.json'

    try:
        with open(metadata_path, "r") as f: 
            metadata = json.load(f)

        datasets = []
        for fname in metadata['files']:
            fname = problem_set_root / fname
            data = sub_parameters.load(load_path=fname)
            if data:
                datasets.append(data)
            else:
                raise AssertionError('Decomposition data'
                                     f'not found at {fname}')

        print(f"Data from {metadata['created_at']} has been loaded.")

    except FileNotFoundError:
        params = parameters.load(data_root = data_root,
                                service_id = service_id,
                                partition = partition)
        
        if not params:
            raise AssertionError("Dataset has not been created yet")
        
        datasets = build_subproblems(problem_set_root,
                                     time_horizon,
                                     params)

    return problem_set_root, datasets


def build_subproblems(data_root: Path, time_horizon: int,
                      params: parameters)-> list[sub_parameters]:
    """Create datasets for each subproblem.
    
    Parameters
    ----------
    data_root: Path
        /{transit_agency}_data/{service_id}
    """
    # Get the start and end timesteps of each subproblem
    time_intervals = list(range(0,
                                params.config.length_of_day,
                                int(time_horizon/2)))
    if time_intervals[-1] < params.T_max:
        time_intervals.append(params.T_max)

    # Create subproblem datasets. Save data and metadata
    files = []
    datasets = []
    interval_bounds = []
    with Progress() as progress:
        data_gen_task = progress.add_task(description='Data Generation',
                                 total = len(time_intervals) - 2)
        for i, _ in enumerate(time_intervals[1:-1], start = 1):
            data = sub_parameters(params = params,
                                  i = i,
                                  time_intervals = time_intervals)
            interval_bounds.append((i, data.curr_start, data.curr_end))
            filename = data.save(data_root, i)
            files.append(str(filename))
            datasets.append(data)
            progress.advance(data_gen_task)

        metadata = {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "n_intervals": len(time_intervals) - 2,
            "interval_bounds": interval_bounds,  # in timesteps
            "files": files
        }
    
        metadata_path = data_root / 'metadata.json'
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
    
        progress.console.print("Created new data at "
                               f"{metadata['created_at']}.")

    return datasets

# ============================================================
# %% Heuristic
# ============================================================
class FixedKeyDict(dict):
    """Allow modifying existing keys but prevents adding new ones."""

    def __init__(self, *args, **kwargs):
        # 1. Initialize the parent dict with data first
        super().__init__(*args, **kwargs)
        # 2. Mark initialization as complete
        self.initialized = True

    def __setitem__(self, key, value):
        """Allow modifying existing keys, but blocks new ones after init."""
        # Only enforce the restriction after __init__ is finished
        if self.initialized == True and key not in self:
            raise KeyError(f"Cannot add new key: {key!r}")
        super().__setitem__(key, value)

def flow_conservation(idx: int, b: str, data: sub_parameters, 
                      route: list[tuple[str|int, int]], soc: float|None,
                      deadhead_starts: dict[str, list],
                      future_trip_starts: dict[tuple[int, int], list]):
    """Complete arc assignments for this bus in the time interval.
    
    Assign any more feasible trips and preserve flow conservation also.

    Parameters
    ----------
    idx
    b
    data
    route
    soc
    deadhead_starts
    future_trip_starts
    
    Returns
    -------
    route
    soc
    """
    last_node = route[-1]
    m = last_node
    t = m[1]

    # Check for the existence of a deadhead that leads to a trip
    while t < data.curr_end:
        if m in deadhead_starts:
            candidates = []
            for deadhead_arc in deadhead_starts[m]:
                _, n = deadhead_arc # ofc deadhead_start == m
                deadhead_time = n[1] - m[1]
                # check if there's a trip ahead after deadheading to n
                # from time deadhead arrives at n to end of interval
                if n in future_trip_starts and future_trip_starts[n]:
                    # Remove trip from trip starts s
                    (trip_start, trip_end) = future_trip_starts[n].pop(0)

                    if b in data.B['BEB']:
                        i = data.L.index(m[0])
                        j = data.L.index(n[0])
                        deadhead_ec = data.theta[i][j]
                        rem_charge = soc - deadhead_ec

                        i = data.L.index(trip_start[0])
                        j = data.L.index(trip_end[0])
                        trip_ec = data.theta[i][j]
                        rem_charge = rem_charge - trip_ec

                        if rem_charge >= data.soc_lb:
                            candidates.append((deadhead_time,
                                               deadhead_ec,
                                               trip_ec,
                                               deadhead_arc,
                                               (trip_start, trip_end)))
                    else:
                        candidates.append((deadhead_time,
                                           None,
                                           None,
                                           deadhead_arc,
                                           (trip_start, trip_end)))


            if candidates:
                _, deadhead_ec, trip_ec,\
                (deadhead_start, deadhead_end),\
                (trip_start, trip_end) = min(candidates, key=lambda a: a[0])

                assert deadhead_start == m, "Something went wrong"

                route.extend([deadhead_end])
                m = deadhead_end
                t = m[1]
                if b in data.B["BEB"]:
                    soc -= deadhead_ec

                for d in range(t, trip_start[1]):
                    if d < data.curr_end:
                        n = (m[0], d + 1)
                        wait_arc = (m, n)
                        assert wait_arc in data.A4,\
                            f"Model {idx} - {wait_arc} does not exist"
                        route.extend([n])
                        m = n
                        t = m[1]
                break

        n = (m[0], t + 1)
        if (m, n) in data.A4:
            route.extend([n])
            m = n
            t = m[1]
        else:
            break

    if t < data.curr_end:
        # go back to last node and wait at a garage instead
        m = last_node
        t = m[1]
        i = route.index(m)
        route = route[:i + 1]

        for d in range(m[1], data.curr_end):
            n = (m[0], d)
            possible_pull_ins = [a for a in data.A3 if a[0] == n]
            possible_pull_ins.sort(key=lambda a: a[1][1])
            if possible_pull_ins:
                if b in data.B['BEB']:
                    # choose whichever pull in arrives first
                    pull_in_start, pull_in_end = possible_pull_ins[0]
                    i = data.L.index(pull_in_start[0])
                    j = data.L.index(pull_in_end[0])
                    pull_in_ec = data.theta[i][j]
                    rem_charge = soc - pull_in_ec

                    if rem_charge >= data.soc_lb:
                        # bus takes pull in arc
                        for s in range(t, d):
                            waiting_node = (m[0], s + 1)
                            route.extend([waiting_node])

                        assert route[-1] == pull_in_start, "What the hell"
                        route.extend([pull_in_end])
                        soc = rem_charge
                        m = pull_in_end
                        # bus waits at garage until end of interval
                        for d in range(pull_in_end[1], data.curr_end):
                            if d < data.curr_end:
                                n = (m[0], d + 1)
                                wait_arc = (m, n)
                                assert wait_arc in data.A4,\
                                f"Model {idx} - {wait_arc} does not exist"
                                route.extend([n])
                                m = n
                        t = m[1]
                        break
                else:
                    pull_in_start, pull_in_end = possible_pull_ins[0]
                    route.extend([pull_in_end])
                    m = pull_in_end

                    # bus takes pull in arc
                    for s in range(t, d):
                        waiting_node = (m[0], s + 1)
                        route.extend([waiting_node])

                    assert route[-1] == pull_in_start, "What the hell"
                    route.extend([pull_in_end])
                    m = pull_in_end

                    # bus waits at garage until end of interval
                    for d in range(pull_in_end[1], data.curr_end):
                        if d < data.curr_end:
                            n = (m[0], d + 1)
                            wait_arc = (m, n)
                            assert wait_arc in data.A4,\
                            f"Model {idx} - {wait_arc} does not exist"
                            route.extend([n])
                            m = n
                    t = m[1]
                    break

    # Hail Mary
    if t < data.curr_end:
        feasible_route = search(idx, b, last_node, soc, route, data)
        if not feasible_route:
            raise AssertionError("No feasible route.")
        else:
            m = feasible_route[-1]

    # return to sink node
    return_to_sink = (m, data.sink)
    assert return_to_sink in data.A,\
        f"Cannot return to sink from {m}"

    route.extend([data.sink])
    route.extend([data.source])

    return route, soc, future_trip_starts

def search(idx: int, b: str, curr_node: tuple, soc: float|None, 
           route: list, data: sub_parameters):
    """Recursive search for feasible route to the end of the time interval."""
    if curr_node[1] >= data.curr_end:
        return route 
    
    possible_arcs = [a for a in data.A if a[0] == curr_node]

    if b in data.B['BEB']:
        possible_arcs = [
        (m, n) for (m, n) in possible_arcs
        if soc - data.theta[data.L.index(m[0])][data.L.index(n[0])]
        >= data.soc_lb
        ]

    # Take arc that reaches furthest possible time
    if possible_arcs:
        for (m, n) in possible_arcs.sort(key=lambda x: x[1][1], reverse = True):
            i = data.L.index(m[0])
            j = data.L.index(n[0])
            rem_charge = soc - data.theta[i][j]

            route.extend([n])
            result = search(idx, b, n, rem_charge, route, data)

            if result is not None:
                return result

            # Otherwise, it's a dead end
            route.pop()

    return None

# Assumes set of trips A1 is sorted by start time
def greedy_heuristic(idx: int, data: sub_parameters, bus_routes: dict,
                     bus_arrival_soc: dict):
    r"""
    Provide a greedy solution to warm start the VSP.

    Parameters
    ----------
    data: sub_parameters
        Data for this sub problem
    bus_routes: dict[str, list[tuple[str|int, int]]]
        Maps bus id (str) to the sequence of nodes it's taken
    bus_arrival_soc: dict[str, float]
        Maps BEB bus id (str) to its current SOC
    completed_trips: list[tuple[tuple[str, int], tuple[str, int]]]
            List of all the trips (arcs) that have been completed so far

    Returns
    -------
    x : dict[tuple[str, tuple[tuple[str, int], tuple[str, int]]], float]
        Maps bus, arc pairs to float, 1.0 if bus b takes arc a, 0.0 otherwise
    delta : dict[tuple[str, tuple[str, int]], float]
        Maps BEB bus id (str) to its SOC on arrival at each node it visits
    """
    # Get lists of unassigned trips and unused buses
    # Already has completed trips removed
    unassigned_trips = data.A1.copy()

    unused_buses = [b for k in data.K for b in data.B[k]
                        if b not in bus_routes]

    bus_left_source = defaultdict(bool)

    # Get trips starting AFTER this time interval
    future_trip_starts = {k : v
                   for k, v in data.params.trip_starts.items()
                   if k[1] >= data.curr_end}

    # deadheads in this time interval
    deadhead_starts = defaultdict(list)
    for (n, m) in data.A2:
        deadhead_starts[n].append((n,m))
    for key in deadhead_starts:
        deadhead_starts[key].sort(key=lambda a: a[1][1])

    # ---- Initialize all variables to 0.0
    x = FixedKeyDict({
        (b, a): 0.0
         for k in data.K
         for b in data.B[k]
         for a in data.A
        })

    delta = FixedKeyDict({
        (b, n): 0.0
         for b in data.B["BEB"]
         for n in data.N
        })

    alpha = FixedKeyDict({
        (b, a): 0.0
        for b in data.B['BEB']
        for a in data.A4
        })

    big_delta = FixedKeyDict({
        (b, n): 0.0
        for b in data.B["BEB"]
        for n in data.N if n[0] in data.S
        })

    bus_routes = defaultdict(list)
    bus_soc = defaultdict(float)

    # Repeat this loop until all the trips in this interval are assigned a bus
    while unassigned_trips:
        # Work on assigning the next trip chronologically
        current_trip = unassigned_trips.pop(0)
        trip_start, trip_end = current_trip
        trip_start_loc, trip_start_t = trip_start

        i = data.L.index(trip_start_loc)
        j = data.L.index(trip_end[0])
        trip_ec = data.theta[i][j]

        # ----- Bus already in use can serve the trip
        # Candidates = (b, waiting_time, deadhead_time, deadheac_ec, deadhead)
        candidates = []
        for b, route in bus_routes.items():
            last_node = route[-1]
            bus_curr_loc, bus_avail_t = last_node

            # source -> last_node
            # bus moves from 'source' to its previous known location
            if not bus_left_source[b]:
                a = (data.source, last_node)
                assert a in data.A, f"Model {idx} - {a} not in set A"
                bus_routes[b].extend(list(a))
                if b in data.B["BEB"]:
                    bus_soc[b] = bus_arrival_soc[b]
                bus_left_source[b] = True

            # 1. Bus won't be free in time to complete this trip
            if bus_avail_t > trip_start_t:
                continue

            # 2. Bus is already at location to start trip
            if bus_curr_loc == trip_start_loc:
                # Check if continuous waiting is possible
                if all(((bus_curr_loc, t), (bus_curr_loc, t + 1)) in data.A4
                       for t in range(bus_avail_t, trip_start_t)):
                    deadhead_time = trip_start_t - bus_avail_t
    
                    # Check for sufficient charge
                    if b in data.B['BEB']:
                        if bus_soc[b] - trip_ec >= data.soc_lb:
                            candidates.append((b, 0, deadhead_time, 0, None))
                    else:
                        candidates.append((b, 0, deadhead_time, None, None))
                    continue

            # 3. Deadhead to trip exists
            for t in range(trip_start_t, bus_avail_t - 1, -1):
                deadhead = ((bus_curr_loc, t), trip_start)
                if deadhead in data.A2:
                    # Check if continuous waiting between bus available time
                    # and deadhead start time is possible
                    if all(((bus_curr_loc, d), (bus_curr_loc, d + 1)) in data.A4
                        for d in range(bus_avail_t, t)):
                        #includes waiting
                        waiting_time = t - bus_avail_t
                        deadhead_time = trip_start_t - t
    
                        # Check for sufficient charge
                        if b in data.B['BEB']:
                            i = data.L.index(bus_curr_loc)
                            j = data.L.index(trip_start_loc)
                            deadhead_ec = data.theta[i][j]
                            rem_charge = bus_soc[b] - trip_ec - deadhead_ec
                            if rem_charge >= data.soc_lb:
                                candidates.append((b, waiting_time,
                                                   deadhead_time, deadhead_ec,
                                                   deadhead))
                                break
                        else:
                            candidates.append((b, waiting_time, deadhead_time,
                                               None, deadhead))
                            break

        if candidates:
            # Choose bus to serve the trip
            best_key = min((c[2], c[1]) for c in candidates)
            candidates = [c for c in candidates if (c[2], c[1]) == best_key]
            b, _, _, deadhead_ec, deadhead = candidates[0]
            last_node = bus_routes[b][-1]

            # If bus is at trip start location, bus waits until trip starts
            if deadhead == None:
                for t in range(last_node[1], trip_start[1]):
                    m = (last_node[0], t)
                    n = (last_node[0], t + 1)
                    wait_arc = (m, n)
                    assert wait_arc in data.A4,\
                        f"Model {idx} - {wait_arc} does not exist"
                    bus_routes[b].extend([n])
                
                assert bus_routes[b][-1] == trip_start, "Can't serve this trip."
                bus_routes[b].extend([trip_end])
                if b in data.B["BEB"]:
                    bus_soc[b] -= trip_ec

            # Otherwise, bus waits then deadheads to trip start
            else:
                deadhead_start, deadhead_end = deadhead
                assert deadhead in data.A2,\
                    f"Model {idx} - {deadhead} is not a feasible deadhead"

                for t in range(last_node[1], deadhead_start[1]):
                    m = (last_node[0], t)
                    n = (last_node[0], t + 1)
                    wait_arc = (m, n)
                    assert wait_arc in data.A4,\
                        f"Model {idx} - {wait_arc} does not exist"
                    bus_routes[b].extend([n])

                assert bus_routes[b][-1] == deadhead_start,\
                    "Can't serve this trip."
                bus_routes[b].extend([deadhead_end])
                if b in data.B["BEB"]:
                    bus_soc[b] -= deadhead_ec

                assert bus_routes[b][-1] == trip_start,\
                    "Can't serve this trip."
                bus_routes[b].extend([trip_end])
                if b in data.B["BEB"]:
                    bus_soc[b] -= trip_ec

        # ----- 2. Pull an unused bus out of garage to serve trip
        elif unused_buses:
            b = unused_buses.pop(0)
            possible_pull_outs = [a for a in data.A3 if a[1] == trip_start]

            assert possible_pull_outs, "Model {idx} - No possible pull outs"

            # Use shortest pull out arc
            pull_out_arc = max(possible_pull_outs, key=lambda t: t[0][1])
            pull_out_start, pull_out_end = pull_out_arc

            if pull_out_start[1] <= data.curr_start:
                # 1: source -> garage
                a = (data.source, pull_out_start)
                assert a in data.A, f"Model {idx} - {a} isn't in set A"
                bus_routes[b].extend(list(a))
                bus_soc[b] = data.soc_ub
                bus_left_source[b] = True
            else:
                # 1a: source-> garage 
                a = (data.source, (pull_out_start[0], data.curr_start))
                assert a in data.A, f"Model {idx} - {a} isn't in set A"
                bus_routes[b].extend(list(a))
                bus_soc[b] = data.soc_ub
                bus_left_source[b] = True

                # 1b: wait at garage for pull out start
                for t in range(data.curr_start, pull_out_start[1]):
                    m = (pull_out_start[0], t)
                    n = (pull_out_start[0], t + 1)
                    wait_arc = (m, n)
                    assert wait_arc in data.A4, "Can't wait here"
                    bus_routes[b].extend([n])

            # 2: garage -> trip_start
            assert bus_routes[b][-1] == pull_out_start, "oof"
            bus_routes[b].extend([pull_out_end])

            # 3: trip_start -> trip_end
            assert bus_routes[b][-1] == trip_start, "oof"
            bus_routes[b].extend([trip_end])

        else:
            raise AssertionError("Model {idx} - This trip can't be completed")

    if bus_routes:
        for b, route in bus_routes.items():
            if b in data.B['BEB']:
                soc = bus_soc[b]
            else:
                soc = None
            route, soc, future_trip_starts =\
                flow_conservation(idx, b, data, route, soc, deadhead_starts,
                                  future_trip_starts)

            if b in bus_arrival_soc:
                delta[b, route[1]] = bus_arrival_soc[b]
            elif b in data.B['BEB']:
                delta[b, route[1]] = data.soc_ub
            for i, _ in enumerate(route[:-1]):
                m = route[i]
                n = route[i + 1]
                a = (m, n)
                x[b, a] = 1.0
                if b in data.B['BEB'] and i >= 1:
                    if m[0] in data.L and n[0] in data.L:
                        i = data.L.index(m[0])
                        j = data.L.index(n[0])
                        ec = data.theta[i][j]
                    else:
                        ec = 0
                    delta[b, n] = delta[b, m] - ec

    return x, alpha, delta, big_delta

# ============================================================
# %% Gurobi solve
# ============================================================

def iterate(data_root: Path, datasets: list[sub_parameters]):
    """Run each mdvsp and connect the solution of sequential runs.

    Parameters
    ----------
    data_root: pathlib.Path
        /{transit_agency}_data/{service_id}
        Used to save the results or, in case of model infeasibility,
        .ilp file
    datasets: list[sub_parameters]
        List of objects that store data for each sub_problem
    """
    #Initialize data transfer variables
    last_arc = {}
    bus_arc_assign = {}
    bus_arrival_soc = {}
    bus_grg_assign = {}
    bus_routes = defaultdict(list)
    completed_trips = []
    performance_results = []

    with Progress(BarColumn(),
                  TaskProgressColumn(),
                  TimeElapsedColumn(),
                  TextColumn("•"),
                  TextColumn("Trips={task.completed}/{task.total}")
        ) as progress:

        mdvsp_task =\
            progress.add_task('Solve MDVSP', total=len(datasets[0].params.A1))

        for idx, data in enumerate(datasets, start=1):
            '''Use results from last run :)'''
            if last_arc:
                for arc in completed_trips:
                    # Trip has already been completed
                    if arc in data.A1:
                        data.A1.remove(arc)
                        if arc not in data.A2:
                            data.A.remove(arc)

                for b in last_arc:
                    # x[b, (source, final_node)] = 1
                    final_node = last_arc[b][1]

                    fixed_start_arc = (data.source, final_node)
                    if fixed_start_arc not in data.A:
                        data.A.append(fixed_start_arc)

                    if final_node not in data.N:
                        data.N.append(final_node)

                    fixed_end_arc = None
                    #If the arc does not end in this subproblem
                    #The bus can only go from source to here to sink again
                    if final_node[1] >= data.curr_end:
                        fixed_end_arc = (final_node, data.sink)

                        if fixed_end_arc not in data.A:
                            data.A.append(fixed_end_arc)

                    bus_arc_assign[b] = (fixed_start_arc, fixed_end_arc)

            '''-------------BEGIN GUROBI MODEL-------------------'''
            with gp.Env(params={"OutputFlag": 0}) as env,\
                gp.Model("vsp", env=env) as model:

                '''------- -----DECISION VARIABLES----------------'''
                x = model.addVars([(b, a)
                                   for k in data.K
                                   for b in data.B[k]
                                   for a in data.A],
                                   vtype=GRB.BINARY,
                                   name='x')

                alpha = model.addVars([(b, a)
                                       for b in data.B['BEB']
                                       for a in data.A4],
                                      vtype=GRB.BINARY,
                                      name='alpha')

                delta = model.addVars([(b, n)
                                       for b in data.B['BEB']
                                       for n in data.N],
                                      vtype=GRB.CONTINUOUS,
                                      name='delta')

                big_delta = model.addVars([(b, n)
                                          for b in data.B["BEB"]
                                          for n in data.N if n[0] in data.S],
                                          vtype=GRB.CONTINUOUS,
                                          lb=0,
                                          ub=data.soc_ub,
                                          name='big_delta')

                model.update()
                M = 1000000
    
                '''-------------Constraints---------------------'''
                #Add arc and charge constraints from prev. subproblem results
                if bus_arc_assign:
                    for k in data.K:
                        for b in data.B[k]:
                            if b in bus_arc_assign:
                                # ---- 0.1 bus starts where it left off
                                fixed_start_arc = bus_arc_assign[b][0]
                                model.addConstr(x[b, fixed_start_arc] == 1,
                                                name="c0.1")

                                # ---- 0.2 bus ends where it left off
                                fixed_end_arc = bus_arc_assign[b][1]
                                if fixed_end_arc:
                                    model.addConstr(x[b, fixed_end_arc] == 1,
                                                    name="c0.2")

                                # ---- 0.3 state of charge from last subproblem
                                if b in data.B['BEB']:
                                    assert b in bus_arrival_soc,\
                                        f"SOC of BEB {b} is unknown!r"
                                    start_node = fixed_start_arc[1]
                                    start_soc = bus_arrival_soc[b]
                                    model.addConstr(delta[b, start_node]
                                                    == start_soc,
                                                    name="c0.3")

                            else:
                                # ---- 0.4 bus must start subproblem at a garage
                                # IF this is its first use
                                model.addConstr(
                                    gp.quicksum(
                                        x[b,a]
                                        for a in data.A if
                                        a[0] == data.source and
                                        a[1][0] in data.G)
                                    == gp.quicksum(
                                        x[b,a]
                                        for a in data.A
                                        if a[1] == data.sink),
                                    name="c0.4")

                for k in data.K:
                    for b in data.B[k]:
                        for n in data.N:
                            # ---- 1 Flow conservation
                            model.addConstr(
                                gp.quicksum(x[b, a]
                                            for a in data.A
                                            if a[0] == n)
                                ==
                                gp.quicksum(x[b, a]
                                            for a in data.A
                                            if a[1] == n),
                                name="c1"
                            )

                for k in data.K:
                    for b in data.B[k]:
                        # ---- 2 unit of flow for each vehicle from source node
                        model.addConstr(
                            gp.quicksum(x[b, a]
                                        for a in data.A
                                        if a[0] == data.source
                                        )
                            <=
                            1,
                            name="c2")

                # ---- 3 Prevent flow entering node from exceeding 1
                # ---- if node out degree is 1
                # works with constraint #4 to prevent repeat serving of trip
                for n in data.params.trip_starts:
                    model.addConstr(
                        gp.quicksum(x[b, a]
                        for k in data.K
                        for b in data.B[k]
                        for a in data.A
                        if a[1] == n) - 1
                    <=
                    M * (data.params.node_out_degree[n] - 1),
                    name="c3"
                    )

                for a in data.A1:
                    # ---- 4 Bus trip assignment
                    model.addConstr(
                        gp.quicksum(x[b, a]
                                    for k in data.K
                                    for b in data.B[k])
                        >=
                        1,
                        name="c4"
                    )

                for g in data.G:
                    # ---- 5 Garage capacity
                    model.addConstr(
                        gp.quicksum(x[b, (data.source, (g, data.curr_start))]
                                    for k in data.K
                                    for b in data.B[k]
                                    )
                        +
                        sum(1 for grg in bus_grg_assign.values() if grg == g)
                        <=
                        data.q[g],
                        name="c5"
                    )

                for k in data.K:
                    for b in data.B[k]:
                        # ---- 6a Prevent returns to garages the bus isnt
                        # assigned to
                        if b in bus_grg_assign:
                            assigned_grg = bus_grg_assign[b]
                            model.addConstr(
                                gp.quicksum(x[b,a]
                                            for a in data.A
                                            if a[1][0] in data.G
                                            and a[1][0] != assigned_grg
                                            )
                                ==
                                0,
                                name = "c6a"
                            )

                        if data.curr_end == data.params.T_max:
                            # ---- 6b Bus garage assignment
                            if b in bus_grg_assign:
                                g = bus_grg_assign[b]
                                a = ((g, data.params.T_max), data.sink)
                                model.addConstr(
                                    x[b, a] == 1,
                                    name="c6b"
                                )
                            else:
                            # ---- 6c Bus garage assignment
                                for g in data.G:
                                    model.addConstr(
                                        gp.quicksum(x[b,a]
                                                    for a in data.A
                                                    if a[0] == data.source
                                                    and a[1][0] == g)
                                                    
                                        ==
                                        gp.quicksum(x[b, a]
                                                    for a in data.A
                                                    if a[1] == data.sink
                                                    and a[0][0] == g),
                                        name = "c6c"
                                    )

                for b in data.B['BEB']:
                    for n in data.N:
                        (l, t) = n
                        # ---- 7 Upper limit on arrival charge
                        model.addConstr(
                            delta[b, n]
                            <=
                            gp.quicksum(x[b, a]
                                        for a in data.A
                                        if a[1] == n)
                            *
                            data.soc_ub,
                            name="c7"
                        )
        
                        # ---- 8 Lower limit on arrival charge
                        model.addConstr(
                            delta[b, n]
                            >=
                            gp.quicksum(x[b, a]
                                        for a in data.A
                                        if a[1] == n)
                            * data.soc_lb,
                            name="c8"
                        )


                for a in data.A4:
                    (l, _), (l, _) = a
                    if l in data.S:
                        # ---- 9 charger capacity
                        model.addConstr(
                            gp.quicksum(alpha[b, a]
                                        for b in data.B['BEB']
                                        )
                            <=
                            len(data.C[l]),
                            name="c9"
                        )
        
                for b in data.B['BEB']:
                    for a in data.A4:
                        (n, m) = a
                        (l, _) = n
                        if l in data.S:
                            # ---- 10 can charge at node
                            model.addConstr(
                                big_delta[b, n]
                                <=
                                M * alpha[b, a],
                                name="c10"
                            )
        
                        # ---- 11 can charge at node 2
                        model.addConstr(
                            alpha[b, a]
                            <=
                            x[b, a],
                            name="c11"
                        )
        
                        # ---- 12 charge variation
                        (n, m) = a
                        (l, _), (k, _) = n, m
                        i = data.L.index(l)
                        j = data.L.index(k)
                        if l in data.S:
                            model.addConstr(
                                delta[b, m]
                                ==
                                delta[b, n]
                                - (data.theta[i][j] * x[b, a])
                                + big_delta[b, n],
                                name="c12"
                            )
        
                    for a in data.A:
                        # ---- 13 enough charge for trip
                        # source/sink nodes are not in theta[n][m]
                        (n, m) = a
                        (l, _), (k, _) = n, m
                        if l in data.L and k in data.L:  
                            i = data.L.index(l)
                            j = data.L.index(k)
                            model.addConstr(
                                delta[b, m]
                                >=
                                delta[b, n]
                                - data.theta[i][j]
                                - M * (1 - x[b, a]),
                                name="c13"
                            )

                # ---- Objective Function
                model.setObjective(
                    10 * gp.quicksum(x[b, ((l1, t1), (l2, t2))] * (t2 - t1)
                                     for b in data.B['BEB']
                                     for ((l1, t1), (l2, t2)) 
                                     in list(data.A2) + list(data.A3))
                    +
                    20 * gp.quicksum(x[b, ((l1, t1), (l2, t2))] * (t2 - t1)
                                     for b in data.B['ICEB']
                                     for ((l1, t1), (l2, t2))
                                     in list(data.A2) + list(data.A3))
                    +
                    100000 *
                        gp.quicksum(x[b, a]
                                    for b in data.B['ICEB']
                                    for a in data.A
                                    if a[0] == data.source)
                    +
                    300000 *
                        gp.quicksum(x[b, a]
                                    for b in data.B['BEB']
                                    for a in data.A
                                    if a[0] == data.source),
                    GRB.MINIMIZE)
    
                # ---- Warm start heuristic
                x_start, alpha_start, delta_start, big_delta_start =\
                    greedy_heuristic(idx, data, bus_routes, bus_arrival_soc)

                if not all(v == 0 for v in x_start.values()):
                    for k, v in x_start.items():
                        x[k].Start = v
                    for k, v in delta_start.items():
                        delta[k].Start = v
                    for k in alpha_start:
                        alpha[k].Start = 0.0
                    for k in big_delta_start:
                        big_delta[k].Start = 0.0

                # Aggressive presolve to detect infeasibility
                # as early as possible
                model.Params.Presolve = 2
                # prioritize finding good feasible solutions fast
                model.Params.MIPFocus = 1
                model.Params.MIPGap = 0.01

                model.optimize()

                if model.Status == GRB.INFEASIBLE:
                    model.computeIIS()
                    model.write(str(data_root / 'infeasible.ilp'))
                    raise AssertionError(f"Model {idx} is infeasible")

                last_arc, bus_arrival_soc, bus_grg_assign, bus_routes,\
                    completed_trips = extract_results(idx, data, model,
                                                      bus_routes,
                                                      bus_grg_assign,
                                                      completed_trips)

                record = document_performance(idx, data, model)
                performance_results.append(record)
                progress.advance(mdvsp_task, len(data.A1))

        # Save bus routes to file
        with open(data_root / "bus_routes.json", "w") as file:
            json.dump(bus_routes, file)

        return pd.DataFrame(performance_results)

# ============================================================
# %% Interpret Results
# ============================================================
def extract_results(idx: int, data: sub_parameters, model: gp.Model,
                    bus_routes: dict, bus_grg_assign: dict,
                    completed_trips: list)\
                    ->tuple[dict,dict,dict,dict,list]:
    """Facilitate time decomposition by handling results of each subproblem.

    Parameters
    ----------
    data: sub_parameters
        Data for this sub problem
    model: gp.Model
        optimized gurobi model
    bus_routes: dict[str, list[tuple[str, int]]]
        Maps bus id (str) to list of nodes (tuple) it has visited so far 
        (in sequence)
    bus_grg_assign: dict[str, str]
        Maps bus id (str) to the garage (str) it has been assigned to
    completed_trips: list[tuple[tuple[str, int], tuple[str, int]]]
        List of all the trips (arcs) that have been completed so far

    Returns
    -------
    bus_grg_assign: dict[str, str]
        Add newly used buses and the garage each has been assigned to
    last_arc: dict[str, tuple[tuple[str, int], tuple[str, int]]]
        Maps bus id (str) to the last arc it took in the subproblem (tuple)
    bus_arrival_soc: dict[str, float]
        Maps BEB bus id (str) to its SOC at the end of this time interval
    bus_routes: dict[str, list[tuple[str, int]]]
        Updated to include list of nodes visited in this time interval
    completed_trips: list[tuple[tuple[str, int], tuple[str, int]]]
        Updated list of all the trips (arcs) that have been completed 
        (at any time up to now) to be removed from A1 for future subproblems
    """
    # 1. Reconstruct variables from model results (as floats)
    x = {(b, a): model.getVarByName(f"x[{b},{a}]").X
        for k in data.K
        for b in data.B[k]
        for a in data.A}

    delta = {(b, n): model.getVarByName(f"delta[{b},{n}]").X
        for b in data.B['BEB']
        for n in data.N}

    # 2. Initialize key result metrics
    last_arc = {}
    bus_arrival_soc = {}

    if any(v > 0.99 for v in x.values()):
        buses = [(k, b) for k in data.K for b in data.B[k]]
        for k, b in buses:
            # For each bus
            # a. Get arcs the bus used in this time horizon
            used_arcs = [a for a in data.A if x[b, a] > 0.99]
            completed_trips.extend([a for a in data.A1 if x[b, a] > 0.99])

            if not used_arcs:
                continue

            # b. Infer the bus' route
            node_from = data.source
            route = [node_from]
            last_trip = None #Prolly have to change this later
            while True:
                arc = next(
                    (a for a in used_arcs if a[0] == node_from), None)
                if arc is None:
                    raise AssertionError("Flow conservation violated")
                if arc in data.A1:
                    last_trip = arc
                node_to = arc[1]
                route.append(node_to)
                used_arcs.remove(arc)
                node_from = node_to
                if node_to == data.source:
                    break

            # Route must start with
            # ('source', data.curr_start)
            # and end with
            # ('sink', data.curr_end), ('source', data.curr_start)
            assert len(route) > 3, f"Route {route} is incomplete."

            assert route[-1] == route[0] == data.source, \
                f"Route: {route} doesn't start and end at source"

            assert route[-2] == data.sink, \
                f"Route {route} is incomplete."

            # c. Record bus garage assignment
            if not bus_routes[b]:
                assert any(x[b, a] == 1
                           for a in data.A
                           if a[0] == data.source
                           if a[1][0] in data.G),\
                    f"Bus {b} didn't start its day at a garage.!r"

                grg_assign = route[1][0]
                if grg_assign in data.G:
                    bus_grg_assign[b] = grg_assign

            assert b in bus_grg_assign,\
                f"Bus {b} hasn't been assigned to a garage !r"

            if data.curr_end == data.params.T_max:
                assert route[-3][0] == bus_grg_assign[b],\
                f"Bus {b} did not return to assigned garage {route}!r"

                # Add waiting at assigned garage to left of its route
                start = bus_routes[b][0][1]
                for t in range(start - 1, -1,-1):
                    route = [(bus_grg_assign[b], t)] + route
                break

            # Allows to reduce shortsighted decisions
            # made after the end of the last trip

            # Option 1: Bus started a new trip in this time interval
            if last_trip:
                last_arc[b] = last_trip
                last_node = last_trip[1]

            elif b in bus_routes:
                last_fixed_node = bus_routes[b][-1]
                if tuple(bus_routes[b][-2:]) in data.params.A1:
                    # Option 2: Bus didn't start a trip in idx {idx}
                    # Last trip it completed ends after start of next interval
                    # Decisions made after that trip can still be changed
                    if last_fixed_node[1] >= data.next_start:
                        last_arc[b] = tuple(bus_routes[b][-2:])
                        last_node = last_fixed_node
                        continue
                    # Option 3: Bus didn't start a new trip in this time interval
                    # Last trip it completed ended in this interval
                    # Fix decisions made before the start of the next interval
                    else:
                        start = route.index(last_fixed_node)
                        for i, node in enumerate(route[start:], start=start):
                            if node[1] >= data.next_start:
                                last_node = node
                                last_arc[b] = (route[i-1], route[i])
                                break
                # Option 4: Bus didn't start a new trip in this time interval
                # Last trip it completed ended before this interval even started
                # Fix decisions made before the start of the next interval
                else:
                    start = route.index(last_fixed_node)
                    for i, node in enumerate(route[start:], start=start):
                        if node[1] >= data.next_start:
                            last_node = node
                            last_arc[b] = (route[i-1], route[i])
                            break
            else:
                # Option 5
                # Bus didn't start a new trip in this time interval
                # Bus was used for the first time in this time interval
                # Bus was pulled out to not cmoplete a trip
                raise AssertionError(\
                f"Bus {b} with route {route} has not been assigned any trip")

            # What causes an issue is if the bus was pulled out in this interval
            # for the very first time and it didnt even complete any trips

            # d. If bus is BEB store bus' current soc
            if k == 'BEB':
                bus_arrival_soc[b] = delta[b, last_node]

            fixed_route_end = route.index(last_node)

            # e. Store bus route portion that will remain unchanged
            bus_routes[b].extend(route[1:fixed_route_end + 1])

    return last_arc, bus_arrival_soc, bus_grg_assign, bus_routes,\
        completed_trips

def document_performance(idx: int, data: sub_parameters, model: gp.Model):
    """Document model performance for the paper."""
    row = {
        "iteration": idx,
        "n_trips": len(data.A1),
        "n_vars": model.NumVars,
        "n_bin_vars": model.NumBinVars,
        "n_constrs": model.NumConstrs,
        "n_nnz": model.NumNZs,
        "runtime_s": model.Runtime,
        "obj_val": model.ObjVal if model.SolCount > 0 else None,
        "mip_gap": model.MIPGap if model.SolCount > 0 else None,
        "node_count": model.NodeCount
    }

    return row

def summarize_experiments(data_root: Path, df: pd.DataFrame)-> dict:
    """Summarize experiment results."""
    df.to_csv(data_root /'performance_results.csv', index=False)

    res = [{
        "total_iterations": len(df),
        "total_tasks": df["n_trips"].sum(),
        "total_runtime_s": df["runtime_s"].sum(),
        "mean_iter_time_s": df["runtime_s"].mean(),
        "median_iter_time_s": df["runtime_s"].median(),
        "max_iter_time_s": df["runtime_s"].max(),
        "min_iter_time_s": df["runtime_s"].min(),
        "std_iter_time_s": df["runtime_s"].std(),
        "mean_n_vars": df["n_vars"].mean(),
        "max_n_vars": df["n_vars"].max(),
        "mean_n_constrs": df["n_constrs"].mean(),
        "mean_mip_gap": df["mip_gap"].mean(),
        "max_mip_gap": df["mip_gap"].max(),
    }]

    df = pd.DataFrame(res)
    df.to_csv(data_root /'performance_summary.csv', index=False)

    return res

if __name__ == "__main__":
    user = getpass.getuser()

    parser = argparse.ArgumentParser()
    parser.add_argument('--path',
                        type=str,
                        help='Path to the Data root directory',
                        default=rf'C:\\Users\\{user}\\Documents\\'
                        'GitHub\\Dissertation')

    parser.add_argument('--transit_agency',
                        type=str,
                        choices=['NJT', 'NFTA'],
                        default='NFTA')

    parser.add_argument('--service_id',
                        type=int,
                        choices=[1, 5, 6],
                        help='Which of the three data sets are needed?',
                        default=6)

    parser.add_argument('--partition',
                        type=int,
                        help='Which partition to visualize?',
                        default=0)

    args = parser.parse_args()
    data_root = Path(args.path) / f'{args.transit_agency}_Data'
    run(data_root=data_root, service_id=args.service_id, partition=args.partition)
