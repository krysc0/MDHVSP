"""Helper functions."""
from collections import defaultdict
import math
import pickle
from pathlib import Path
from typing import cast
import pandas as pd
from rich.progress import track
from config import Config

def load_data(data_root: Path, partition: int|None):
    """Load the filtered data from pickle files."""
    path = data_root / 'filtered_data'
    data = {}
    if partition is not None:
        data['trips'] = pd.read_pickle(path / 'partitioned_trips.pkl')
    else:
        data['trips'] = pd.read_pickle(path / 'trips.pkl')

    return {**data,
    'stations': pd.read_pickle(path / 'stations.pkl'),
    'stop_times': pd.read_pickle(path / 'stop_times.pkl'),
    'stops': pd.read_pickle(path / 'stops.pkl'),
    'garages': pd.read_pickle(path / 'garages.pkl'),
    }


def filter_problem_set(data: dict, service_id: int|None,  
                       partition: int|None)->dict[str, pd.DataFrame]:
    """Set the config params."""
    # Filter data for service_id
    if service_id is not None:
        data['trips'] = data['trips'][
                        data['trips']['service_id'] == service_id]

    #problem_set is used to store the spatial decomposition set
    if partition is not None:
        data['trips'] = data['trips'][
                        data['trips']['partition'] == partition]

    trip_ids = set(data['trips']['trip_id'])
                    
    data['stop_times'] = data['stop_times'][
                        data['stop_times']['trip_id'].isin(trip_ids)]

    return data

def set_config(data_root: Path, stop_times_df: pd.DataFrame,
               t_duration: int, full_charge_t: int, num_charge_pts: int):
    """Use data sample to set the values of the config params."""
    # Convert time to full from seconds to timesteps
    # assuming the day starts at 12am
    config = Config(
        length_of_day= 0,
        start_of_day = '00:00:00',
        t_duration= t_duration,
        charge_checkpts= [],
        osrm_cache= {}
    )
    discrete_df = stop_times_df.copy()
    discrete_df = discretize_dept_times(config, discrete_df)

    min_idx = discrete_df['departure_time'].idxmin()
    earliest_departure = stop_times_df.loc[min_idx, 'departure_time']

    h, _, _ = map(int, earliest_departure.split(':'))
    h = max(0, h - 2) #TODO: adjust for service_id being used

    '''There wasn't a feasible pull out for all trips 
    because start of day was too close to the first trip
    to fix it i just made start of day an hour earlier than it needs to be
    '''

    #Get max time given the new day start
    discrete_start_of_day = (int(h) * 3600) / t_duration
    days_length = discrete_df['departure_time'].max()\
        - discrete_start_of_day
    # round to the nearest 30 minutes
    # add 60/120 minutes to allow for garage return
    days_length = ((math.ceil(days_length / 30) * 30)
                    + int(300 * 60 / t_duration))

    # first convert full_charge t from minutes to seconds
    time_to_full = convert_time_to_discrete(config,
                                            full_charge_t * 60,
                                            'duration')

    charging_intervals = [(i + 1) * int(time_to_full/num_charge_pts)
                          for i in range(num_charge_pts)]

    config = Config(
        length_of_day= days_length,
        start_of_day = f'{h:02}:00:00',
        t_duration= t_duration,
        charge_checkpts= charging_intervals,
        osrm_cache= load_cache(data_root)
    )

    return config

def prep_dataframes(data: dict[str, pd.DataFrame], config: Config):
    """Prepare all the dataframes for processing.

    Parameters
    ----------
    data: dict
    config

    Returns
    -------
    garages_df: pd.DataFrame
        - garage_name (str) : Name of garage
        - garage_lat (float) : Latitude of garage
        - garage_lon (float) : Longitude of garage
    
    stations_df: pd.DataFrame
        - stop_id (str) : Name/identifier of stop
        - stop_name (str) : Name of stop
        - stop_lat (float) : Latitude of stop
        - stop_lon (float) : Longitude of stop

    stops_df: pd.DataFrame
        - stop_id (str) : Name/identifier of stop
        - stop_name (str) : Name of stop
        - stop_lat (float) : Latitude of stop
        - stop_lon (float) : Longitude of stop

    stop_times_df: pd.DataFrame
        - trip_id (str) : Name/identifier of trip
        - departure_time (str) : Departure time at stop in timesteps
        - stop_id (str) : Name/identifier of stop
        - stop_sequence (int) : Order of stop in trip
        - shape_dist_traveled (float) : Distance traveled along the route  

    trips_df: pd.DataFrame
        - trip_start_time (int) : Departure time in timesteps
        - first_stop_id (str) : Name/identifier of first stop
        - first_stop_lat (float) : Latitude of first stop
        - first_stop_lon (float) : Longitude of first stop
        - trip_end_time (int) : Departure time at last stop in timesteps
        - last_stop_id (str) : Name/identifier of last stop
        - last_stop_lat (float) : Latitude of last stop
        - last_stop_lon (float) : Longitude of last stop
        - dist_traveled (float)
        - trip_duration (int)
        - route_id (int)

    trips_df: pd.DataFrame
        - route_id (str) : Name/identifier of route
        - service_id (str) : Name/identifier of service
        - trip_id (str) : Name/identifier of trip

    """
    stop_times_df = discretize_dept_times(config, data['stop_times'])

    stops_df, stop_times_df = build_terminal_stops_df(data['stops'],
                                                      stop_times_df)

    trips_df = detail_trips_df(stop_times_df, data['trips'])
    
    stations_df = data['stations'][
                  data['stations']['stop_id'].isin(stops_df['stop_id'])]

    return data['garages'], stations_df, stops_df, stop_times_df, trips_df


def build_terminal_stops_df(stops_df: pd.DataFrame, stop_times_df : pd.DataFrame
    )->tuple[pd.DataFrame, pd.DataFrame]:
    """Change stops_df to only include terminal stops.

    Parameters
    ----------
    stops_df
    stop_times_df

    Returns
    -------
        stops_df : pd.DataFrame
            remade stops_df to only store the location of terminal_stops
        stop_times_merged: pd.DataFrame
            merged the stop_times with stops_df on stop_id
    """
    stop_times_df = stop_times_df.sort_values(['trip_id', 'stop_sequence'])
    stop_times_merged = stop_times_df.merge(
        stops_df[['stop_id', 'stop_lat', 'stop_lon']],
        on='stop_id', how='left')

    first_stops_df = (
        stop_times_merged.groupby('trip_id')
        .agg(
            stop_id=('stop_id', 'first'),
            stop_lat=('stop_lat', 'first'),
            stop_lon=('stop_lon', 'first')
        )
        .reset_index()
    )

    last_stops_df = (
        stop_times_merged.groupby('trip_id')
        .agg(
            stop_id=('stop_id', 'last'),
            stop_lat=('stop_lat', 'last'),
            stop_lon=('stop_lon', 'last')
        )
        .reset_index()
    )

    stops_df = pd.concat([first_stops_df, last_stops_df],
                                ignore_index=True)

    stops_df = stops_df.drop(columns=['trip_id']).drop_duplicates()

    return stops_df, stop_times_merged

def discretize_dept_times(config: Config,
                          stop_times_df: pd.DataFrame)->pd.DataFrame:
    """Convert departure times from hhmmss to discrete times in set Tau."""
    stop_times_df['departure_time'] = stop_times_df['departure_time']\
        .apply(
            lambda t:convert_time_to_discrete(
                config,
                t,
                'tod'))

    return stop_times_df

def detail_trips_df(stop_times_df: pd.DataFrame,
                    trips_df: pd.DataFrame)->pd.DataFrame:
    """Create a df with the terminal stops for each trip and their locations.

    Parameters
    ----------
    stop_times_df: pd.DataFrame
        identifies the stop times, locations and sequence on each trip
    trips_df: pd.DataFrame
        identifies the route_id of each trip

    Returns
    -------
    detailed_trips_df : pd.DataFrame
        identifies the location of first and last bus stop of each trip
        and trip duration
    """
    stop_times_df = stop_times_df.sort_values(['trip_id', 'stop_sequence'])

    detailed_trips_df = (
        stop_times_df.groupby('trip_id')
        .agg(
            first_stop_id=('stop_id', 'first'),
            first_stop_lat=('stop_lat', 'first'),
            first_stop_lon=('stop_lon', 'first'),
            trip_start_time=('departure_time', 'first'),
            last_stop_id=('stop_id', 'last'),
            last_stop_lat=('stop_lat', 'last'),
            last_stop_lon=('stop_lon', 'last'),
            trip_end_time=('departure_time', 'last'),
            dist_traveled=('shape_dist_traveled', 'last'),
            num_stops = ('stop_sequence', 'last')
        )
        .reset_index()
    )

    detailed_trips_df = detailed_trips_df.merge(
        trips_df[['trip_id', 'route_id', 'service_id']],
        on='trip_id', how='left')

    detailed_trips_df['trip_duration'] = \
        detailed_trips_df['trip_end_time'] - \
        detailed_trips_df['trip_start_time']

    return detailed_trips_df

def get_charging_stations(stations_df: pd.DataFrame)->list:
    """Use the bus terminal/ transit center bus stops as charging locations."""
    return stations_df['stop_id'].tolist()

def get_arcs(config: Config, garages_df: pd.DataFrame,
             stations_df:pd.DataFrame, stops_df: pd.DataFrame,
             trips_df: pd.DataFrame):
    """Return the arcs needed.

    Returns
    -------
    arcs : dict[list]
    {
     (node1, node2) : [    {type : str,
                            trip_id : int,
                            time_window: tuple(int),
                            distance : int,
                            duration : int},
                           {type : str
                            trip_sequence : tuple(int),
                            time_window: int,
                            distance : int,
                            duration : int}
                          ]
     }
    """
    # one for each trip
    trip_arcs = get_trip_arcs(trips_df)

    stations = get_charging_stations(stations_df)

    arriving_arcs, departing_arcs = arrivals_n_departures(trips_df,
                                                          trip_arcs)

    all_deadhead_arcs = get_all_deadheads(config, stops_df)

    #Cross join terminal stops and garages
    pull_inout_df = pd.merge(trips_df, garages_df, how='cross')
    pull_inout_arcs = get_pull_inout_arcs(config, pull_inout_df)

    _, deadhead_trip_arcs = deadhead_reduction(config,
                                            arriving_arcs, departing_arcs, 
                                            all_deadhead_arcs,
                                            pull_inout_arcs)

    deadhead_charge_arcs = get_double_deadheads(config,
                                                all_deadhead_arcs,
                                                arriving_arcs,
                                                departing_arcs,
                                                stations)

    additional_deadheads = get_charger_deadheads(config,
                                                 arriving_arcs,
                                                 departing_arcs,
                                                all_deadhead_arcs,
                                                stations)

    reduced_deadhead_arcs = merge_dicts([pull_inout_arcs, deadhead_trip_arcs,
                                deadhead_charge_arcs, additional_deadheads])

    # Merge all the arcs into a single dict
    all_arcs = merge_dicts([trip_arcs, reduced_deadhead_arcs])

    return list(reduced_deadhead_arcs.keys()), all_arcs

def merge_dicts(all_dicts: list):
    """Merge a list of dicts into a single dict."""
    result = defaultdict(list)
    for d in all_dicts:
        for k,v in d.items():
            result[k].extend(v)

    return result


def get_trip_arcs(trips_df: pd.DataFrame)->dict[tuple, list]:
    """Get distance and duration of travel between terminal stops of trips."""
    trip_arcs = defaultdict(list)
    trips_df = trips_df.set_index(['first_stop_id', 'last_stop_id',
                                   'trip_id'])
    for row in track(trips_df.itertuples(),
                    total=len(trips_df),
                    description='Get trip arcs'):

        stop_first, stop_last, trip_id = row.Index
        arc = (stop_first, stop_last)

        # Ensure exactly on time arrival of trips
        trip_arcs[arc].append({
            'type' : 'trip',
            'trip_id': trip_id,
            'time_window': (
                            int(cast(float, row.trip_start_time)),
                            int(cast(float, row.trip_end_time))
                            ),
            'distance': row.dist_traveled,
            'duration': int(cast(float, row.trip_duration))
        })

    return trip_arcs

def get_all_deadheads(config: Config, stops_df: pd.DataFrame):
    """Get distance and duration of all possible direct deadheads.

    Returns
    -------
    deadhead_arcs : dict[tuple[str, str], list[dict]]
        Each pair of terminal stops maps to a single deadhead arc between them
        with its type, distance, and duration
    """
    deadhead_arcs = defaultdict(list)

    terminal_stops = stops_df['stop_id'].unique().tolist()
    stop_locations = stops_df.set_index('stop_id').to_dict(orient='index')

    stop_pairs = [(n, m) for n in terminal_stops for m in terminal_stops]

    for n, m in track(stop_pairs, total=len(terminal_stops) ** 2,
                    description = 'Get all deadhead arcs'):
        if n == m:
            continue
        if (n, m) not in deadhead_arcs and (m,n) not in deadhead_arcs:
            lat1, lon1 = list(stop_locations[n].values())
            lat2, lon2 = list(stop_locations[m].values())
            if (n,m) not in deadhead_arcs:
                distance, duration = \
                    routing_data_cache(config, lat1, lon1, lat2, lon2)

                deadhead_arcs[(n,m)].append({
                    'type': 'deadhead',
                    'distance': distance,
                    'duration': duration
                })

            if (m,n) not in deadhead_arcs:
                distance, duration = \
                    routing_data_cache(config, lat2, lon2, lat1, lon1)

                deadhead_arcs[(m,n)].append({
                    'type': 'deadhead',
                    'distance': distance,
                    'duration': duration
                })

    return deadhead_arcs

def arrivals_n_departures(trips_df: pd.DataFrame,
                          trip_arcs: dict)->tuple[dict,dict]:
    """Prepare dict mapping terminal node to arriving and departing trips.
    
    Parameters
    ----------
    trips_df : pd.DataFrame
    trip_arcs

    Returns
    -------
    arriving_arcs : dict[str, list[dict]]
        Each terminal stop m maps to a list of trips arriving at m
        with their trip_id and time of arrival
    departing_arcs : dict[str, list[dict]]
        Each terminal stop n maps to a list of trips departing from n
        with their trip_id and time of departure
    """
    arrivals_lookup_df = trips_df[['trip_id',
                                   'trip_end_time',
                                   'last_stop_lat',
                                   'last_stop_lon']].copy()
    arrivals_lookup_df = arrivals_lookup_df.set_index('trip_id')

    departures_lookup_df = trips_df[['trip_id',
                                     'trip_start_time',
                                     'first_stop_lat',
                                     'first_stop_lon']].copy()
    departures_lookup_df = departures_lookup_df.set_index('trip_id')

    # Get all the arriving trips at node n and all departing trips from node m
    arriving_arcs = defaultdict(list)
    departing_arcs = defaultdict(list)
    for (j, k), trips in trip_arcs.items():
        for trip in trips:
            trip_id = trip['trip_id']
            #lookup the trip arrival time
            arrival_time = arrivals_lookup_df.loc[trip_id].values.\
                                flatten().tolist()[0]

            arriving_arcs[k].append({'trip_id': trip_id,
                                     'toa': arrival_time
                                     })

            departure_time = departures_lookup_df.loc[trip_id].values.\
                                flatten().tolist()[0]

            departing_arcs[j].append({'trip_id': trip_id,
                                     'tod': departure_time
                                     })

    return arriving_arcs, departing_arcs

def first_stage_reduction(deadhead: dict, arriving_n: dict,
                          departing_trips: dict, compatible: dict[str, list])\
                        ->tuple[dict|None, dict]:
    """Earliest trip departing from m compatible with each trip arriving at n.
        
    Parameters
    ----------
    deadhead : dict with keys 'type', 'distance' and 'duration'
        deadhead arc between (stop_id n, stop_id m)
    arriving_n : list of dicts with keys 'trip_id' and 'toa'
        trips that are arriving at stop n 
    departing_trips : dict with keys 'trip_id' and 'tod'
        trip departing from stop m 
    compatible: dict
        Maps each arriving trip at n to a list of compatible 
        departing trips at m

    Returns
    -------
    first_match : dict
        Contains 'type', 'trip_sequence', 'time_window' of candidate deadhead
        that is, earliest trip departing from m compatible with each trip
        arriving at n
    compatible : dict

    Note
    ----
    Time window means different things for different arc types
    For trips - the exact time the trip arc must depart and arrive
    For deadheads - the time the deadhead can earliest depart and latest arrive
    """
    earliest_dep = 1000000
    # Trip A with a_trip_id arrives at stop n at time toa
    toa = int(arriving_n['toa'])
    a_trip_id = arriving_n['trip_id']
    first_match = None

    # For each trip departing from station m
    for departing_m in departing_trips:
        tod = int(departing_m['tod'])
        d_trip_id = departing_m['trip_id']
        # Check if departing_m and arriving_n trips are compatible
        if toa + deadhead['duration'] > tod:
            continue
        compatible[a_trip_id].append(d_trip_id)
        if tod > earliest_dep:
            continue
        earliest_dep = tod
        first_match = {
            'type': 'deadhead',
            'trip_sequence': (a_trip_id, d_trip_id),
            'time_window' : (toa, tod),
            'distance': deadhead['distance'],
            'duration': deadhead['duration']
        }

    return first_match, compatible

def second_stage_reduction(deadheads_nm: list, departing_m: dict)->dict|None:
    """Latest trip arriving at n compatible with trip departing from m.
    
    Parameters
    ----------
    deadheads_nm : list[dict]
        List of dictionaries with keys 'type', 'trip_sequence', 'time_window',
        'distance' and 'duration'. Shows the earliest trip departing from m
        compatible with each trip arriving at n.
    departing_m : dict
        Dictionary with keys 'trip_id' and 'tod'

    Returns
    -------
    l_first_match : dict or None
        The latest matching deadhead arc, or None if no compatible deadhead
        is found.
        Each trip departing from a station m is associated 
        with at most 1 deadhead from station n to m
    """
    d_trip_id = departing_m['trip_id']
    latest_arrival = 0
    l_first_match = None

    for match in deadheads_nm:
        # get all the deadheads with the trip sequence 
        # that has the same departing trip as departing_m
        if match['trip_sequence'][1] != d_trip_id:
            continue

        toa = match['time_window'][0]
        if not (toa > latest_arrival):
            continue

        latest_arrival = toa
        l_first_match = match

    return l_first_match

def third_stage_reduction(config: Config, stop_pair: tuple,
                          pull_inout_arcs: dict, deadhead_arc: dict,
                          penalty: float)->bool:
    """If return to a depot is feasible and worth it discard the deadhead.
        
    Returns
    -------
    depot_return : bool
        True if returning to a depot is feasible and worth it
        over layover at the stop, False otherwise.
    pull_inout_arcs : dict
        updated
    """
    (n,m) = stop_pair
    depot_return = False

    (toa, tod) = deadhead_arc['time_window']

    # model should intrinsically minimize waiting
    waiting_at_stop = tod - (toa + deadhead_arc['duration'])
    assert waiting_at_stop >= 0,\
    "There is a deadhead arc between incompatible trips" +\
    f"{deadhead_arc['trip_sequence']}"

    if waiting_at_stop < 15*(60/config.t_duration):
        return depot_return

    # Get time taken to return to a depot instead of deadhead
    for (stop1, garage1), arc1 in pull_inout_arcs.items():
        if stop1 != n:
            continue
        for (garage2, stop2), arc2 in pull_inout_arcs.items():
            if stop2 != m:
                continue
            if garage1 != garage2:
                continue 

            total_deadhead_duration = arc1[0]['duration'] + arc2[0]['duration']
            waiting_at_depot = tod - (toa + total_deadhead_duration)

            if waiting_at_depot <= 0:
                # Return to depot isn't feasible
                continue

            if waiting_at_depot < (penalty * waiting_at_stop):
                depot_return = True

    return depot_return

def deadhead_reduction(config: Config, arriving_arcs: dict,
                       departing_arcs: dict, all_deadhead_arcs: dict,
                       pull_inout_arcs: dict):
    """Use Kliewer's method to reduce the nuber of deadhead arcs.

    Note
    ----
        Time window for deadhead is between time bus arrives at stop n 
        and time it needs to depart from stop m. Deadhead must be started 
        within this time window and consider its duration.
    """
    deadhead_first_matches = defaultdict(list)
    latest_matches = defaultdict(list)
    compatible = defaultdict(list)

    for n, arriving_trips in track(arriving_arcs.items(),
                                  total=len(arriving_arcs),
                                  description='1st stage reduction'):
        for arriving_n in arriving_trips: # for each trip arriving at n
            for m, departing_trips in departing_arcs.items():
                if n != m:
                    deadhead = all_deadhead_arcs[(n,m)][0]
                else:
                    deadhead = {
                        'type': 'deadhead',
                        'distance': 0,
                        'duration': 0
                    }

                first_match, compatible = \
                    first_stage_reduction(deadhead, arriving_n,
                                          departing_trips, compatible)
                if first_match:
                    deadhead_first_matches[(n,m)].append(first_match)

    # number of compatible trip pairs
    # print(sum(len(value) for value in compatible.values()))
    removed = 0
    for m, departing_trips in track(departing_arcs.items(),
                                    total=len(departing_arcs),
                                    description='2nd & 3rd stage reduction'):
        for departing_m in departing_trips:
            for n, arriving_trips in arriving_arcs.items():

                stop_pair = (n,m)
                deadheads_nm = deadhead_first_matches[stop_pair]

                latest_first_match =\
                    second_stage_reduction(deadheads_nm, departing_m)

                if latest_first_match:
                    depot_return = third_stage_reduction(
                                    config, 
                                    stop_pair, pull_inout_arcs,
                                    latest_first_match, penalty=2)
                    if not depot_return:
                        latest_matches[stop_pair].append(latest_first_match)
                    else:
                        removed += 1

    return deadhead_first_matches, latest_matches

def double_deadhead_reduction(config: Config, node_sequence: tuple,
                              all_deadhead_arcs: dict, stations: list,
                              arriving_n: dict, departing_trips: dict,
                              compatible: dict, deadheads: dict)\
                                ->tuple[dict,dict]:
    """
    Reduce the number of potential charging arcs.
    
    Returns
    -------
    deadheads: dict
        Set of deadhead arcs that can be used for charging
        Earliest trip departing from m compatible
        with each trip arriving at n
        and charging in increments at p.
    """
    (n, m) = node_sequence
    toa = int(arriving_n['toa'])
    a_trip_id = arriving_n['trip_id']
    # layover time and trip id of arriving trip
    layovers = defaultdict(list)

    for p in stations:
        deadhead_np = all_deadhead_arcs[(n, p)][0]
        
        for departing_m in departing_trips:
            tod = int(departing_m['tod'])
            if tod < toa:
                continue
            d_trip_id = departing_m['trip_id']

            deadhead_pm = all_deadhead_arcs[(p, m)][0]
    
            # node_sequence = (n, p, m)

            layover = tod \
                - (toa + deadhead_np['duration'] + deadhead_pm['duration'])

            if layover < config.charge_checkpts[0] or\
                layover > config.charge_checkpts[-1]:
                continue

            # minimize delta from the time to half charge, full charge
            idle_time = [layover - i if layover >= i
                         else i - layover
                         for i in config.charge_checkpts]

            layovers[(d_trip_id, tod)]=idle_time
            layovers[(d_trip_id, tod)].append(p)

            
            compatible[a_trip_id].append((p, d_trip_id))
    
    if layovers:
        candidate_1 = min(layovers.items(), key=lambda k: k[1][0])
        candidate_2 = min(layovers.items(), key=lambda k: k[1][1])
        
        for candidate in [candidate_1, candidate_2]:
            (d_trip_id, tod), [_, __, p] = candidate
            deadhead_np = all_deadhead_arcs[(n, p)][0]
            deadhead_pm = all_deadhead_arcs[(p, m)][0]

            deadheads[(n,p)].append({
                'type': 'charging_deadhead',
                'trip_sequence': (a_trip_id, d_trip_id),
                'time_window': (toa, tod - deadhead_pm['duration']),
                'distance': deadhead_np['distance'],
                'duration':  deadhead_np['duration']
                })
    
            deadheads[(p,m)].append({
                'type': 'charging_deadhead',
                'trip_sequence': (a_trip_id, d_trip_id),
                'time_window': (toa + deadhead_np['duration'],
                                tod),
                'distance': deadhead_pm['distance'],
                'duration': deadhead_pm['duration']
                })

            if candidate_1[0] == candidate_2[0]:
                break
        
    return compatible, deadheads

def get_double_deadheads(config: Config, all_deadhead_arcs: dict,
                          arriving_arcs: dict, departing_arcs: dict,
                          stations: list):
    """Now include deadheads from end of each trip to a charging station."""
    double_deadheads = defaultdict(list)
    compatible = defaultdict(list)
    # deadheads from non-station to station
    # for charging then to non-station
    for n, arriving_trips in track(arriving_arcs.items(),
                                    total = len(departing_arcs),
                                    description='Double deadhead matches'):
        if n in stations:
            continue
        for arriving_n in arriving_trips:
            for m, departing_trips in departing_arcs.items():
                if m in stations:
                    continue

                #keep the earliest departing trip from m after charge
                node_sequence = (n, m)
                compatible, double_deadheads =\
                    double_deadhead_reduction(config,
                                              node_sequence,
                                              all_deadhead_arcs,
                                              stations,
                                              arriving_n,
                                              departing_trips,
                                              compatible,
                                              double_deadheads)

    return double_deadheads

def charge_within_reduce_1(config: Config, arc: tuple, 
                      deadhead: dict, arriving_n: dict,
                       departing_trips: dict, charge_within: dict,
                       compatible: dict):
    """First departure that allows for at least T mins charging at m or m."""
    shortest_layover = (100000, None)
    # Time trip A with a_trip_id arrives at stop n is toa
    toa = int(arriving_n['toa'])
    a_trip_id = arriving_n['trip_id']

    # For each trip departing from another station m
    for departing_m in departing_trips:
        tod = int(departing_m['tod'])
        layover = tod \
            - (toa + config.charge_checkpts[-1] + deadhead['duration'])
        # Check departing_m and arriving_n trips compatible with charging at n
        if layover < config.charge_checkpts[0]:
            continue
        if layover > config.charge_checkpts[-1]:
            continue
        compatible[arriving_n['trip_id']].append(departing_m)
        shortest_layover = (layover, departing_m)

    _, departing_m = shortest_layover
    if departing_m:
        tod = int(departing_m['tod'])
        d_trip_id = departing_m['trip_id']

        charge_within[arc].append({
            'type': 'charging_deadhead',
            'trip_sequence': (a_trip_id, d_trip_id),
            'time_window' : (toa, tod),
            'distance': deadhead['distance'],
            'duration': deadhead['duration']
        })

    return charge_within, compatible

def charge_within_reduce_2(deadheads_nm: list, departing_m: dict)->dict|None:
    """Second stage of arc reduction."""
    d_trip_id = departing_m['trip_id']
    latest_arrival = 0
    l_first_match = None

    for match in deadheads_nm:
        # get all the deadheads with the trip sequence 
        # that has the same departing trip as departing_m
        if match['trip_sequence'][1] != d_trip_id:
            continue

        toa = match['time_window'][0]
        if not (toa > latest_arrival):
            continue

        latest_arrival = toa
        l_first_match = match

    return l_first_match

    
def get_charger_deadheads(config: Config, arriving_arcs: dict, 
                          departing_arcs: dict,
                          all_deadhead_arcs: dict, stations: list):
    """Keep deadhead arc if bus can charge at either stop for x mins."""
    # T to charge from SOC_lower to SOC_upper if current charge is SOC_lower
    kept_deadheads = defaultdict(list)
    charge_within_deadheads = defaultdict(list)
    compatible = defaultdict(list)

    for n, arriving_trips in\
        track(arriving_arcs.items(), total = len(arriving_arcs),
              description='Deadhead - charging within station'):
        for arriving_n in arriving_trips:
            for m, departing_trips in departing_arcs.items():
                if (m not in stations and n not in stations) or m == n:
                    continue
                # trips are compatible if BEB can charge at either m or n
                # for at least T mins between the trips
                stop_pair = (n,m)
                deadhead = all_deadhead_arcs[stop_pair][0]

                kept_deadheads, compatible = \
                    charge_within_reduce_1(config, stop_pair, 
                                           deadhead, arriving_n,
                                           departing_trips, kept_deadheads,
                                           compatible)

    for m, departing_trips in departing_arcs.items():
        for departing_m in departing_trips:
            for n, arriving_trips in arriving_arcs.items():
                if (m not in stations and n not in stations) or m == n:
                    continue

                stop_pair = (n,m)
                deadheads_nm = kept_deadheads[stop_pair]

                match =\
                    charge_within_reduce_2(deadheads_nm, departing_m)

                if match:
                    charge_within_deadheads[stop_pair].append(match)


    return charge_within_deadheads

def get_pull_inout_arcs(config: Config, pull_inout_df: pd.DataFrame):
    """Get distance and duration of arcs to and from the garages."""
    pull_inout_arcs = defaultdict(list)

    for row in track(pull_inout_df.itertuples(),
                    total = len(pull_inout_df),
                    description='Processing pull in/out arcs'):

        pull_in_start = getattr(row, 'last_stop_id')
        pull_in_end = getattr(row, 'garage_name')

        lat1, lon1 = (getattr(row, 'last_stop_lat'),
                    getattr(row, 'last_stop_lon'))

        lat2, lon2 = getattr(row, 'garage_lat'), getattr(row, 'garage_lon')

        distance, duration = routing_data_cache(config,
                                                lat1, lon1, lat2, lon2)

        if getattr(row, 'trip_end_time') + duration < config.length_of_day:
            pull_inout_arcs[(pull_in_start, pull_in_end)].append({
                    'type': 'pull_in',
                    'time_window' : (getattr(row, 'trip_end_time'),
                                    config.length_of_day - 1),
                    #last timestep in set tau
                    'distance': distance,
                    'duration': duration
            })
        else:
            raise ValueError('Days length is invalid. Needs to be later.')

        pull_out_start = getattr(row, 'garage_name')
        pull_out_end = getattr(row, 'first_stop_id')

        lat1, lon1 = getattr(row, 'garage_lat'),  getattr(row, 'garage_lon')
        lat2, lon2 = getattr(row, 'first_stop_lat'),\
                    getattr(row, 'first_stop_lon')

        o_distance, o_duration = routing_data_cache(config, 
                                                    lat1, lon1, lat2, lon2)

        if getattr(row, 'trip_start_time') - o_duration >= 0:
            pull_inout_arcs[(pull_out_start, pull_out_end)].append({
                    'type': 'pull_out',
                    'time_window' : 
                    (getattr(row, 'trip_start_time') - o_duration,
                    getattr(row, 'trip_start_time')),
                    'distance': o_distance,
                    'duration': o_duration
                })
        else:
            raise ValueError("Start of day is invalid. Needs to be earlier.")

    return pull_inout_arcs

def get_network_nodes(stations_df: pd.DataFrame, stops_df: pd.DataFrame,
                      arcs: dict,
                       garages: list, tau: list)\
    ->tuple[list, list, list, list, list, list, list, list, list]:
    """Prepare lists of relevant bus stops U and list of network nodes N.

    Parameters
    ----------
    stations_df : pd.DataFrame
    stops_df: pd.DataFrame
    arcs: dict
        All the arcs with full annotation and details
    garages : list of str
        list of names of garages in bus network
    tau: list of int

    Returns
    -------
    U: list 
        stops, only terminal stops in the case of the 'VSP'
    L: list
        locations, includes bus stops and garages
    N: list
        nodes in time space network
    A1: list 
        trip arcs
    A2: list 
        deadhead arcs
    A3: list 
        pull in/pull out
    A4: list
        waiting and charging
    A: list  
        combination of all arcs plus arcs between sink and garages
    S: list 
        all stations, including those at stops or garages

    Note
    ----
    vehicle can arrive at and depart from a node in the same time step

    """
    terminal_stops = stops_df['stop_id'].unique().tolist()
    locs = terminal_stops + garages
    terminal_stops = set(terminal_stops)
    stations = set(get_charging_stations(stations_df) + garages)
    n = set()
    #trip arcs
    a1 = set()
    #deadhead arcs
    a2 = set()
    #pull in/pull out
    a3 = set()
    # waiting and charging
    a4 = set()

    for (l, k), a in track(arcs.items(), total=len(arcs),
                           description='Prepare N, A'):
        for arc in a:
            #time window - earliest departure and latest arrival of arcs
            (ed, la) = arc['time_window']
            ed, la = int(ed), int(la)
            assert ed >= 0 and la <= tau[-1],\
                "Arc departure or arrival time is outside of set tau"
            duration = arc['duration']
            match arc['type']:

                case 'pull_in': #(u, g)
                    assert k in garages,\
                        f"This arc is misidentified as a pull-in: {arc}"
                    # ONE pull out arc for each trip
                    # Must pull_in immediately at the end of trip or deadhead
                    n.add((l, ed))
                    n.add((k, ed + duration))
                    a3.add(((l, ed), (k, ed + duration)))

                case 'pull_out':
                    assert l in garages,\
                        f"This arc is misidentified as a pull-out: {arc}"
                    # ONE pull out arc for each trip
                    n.add((l, ed))
                    n.add((k, la))
                    a3.add(((l, ed), (k, la)))

                case 'trip':
                    n.add((l, ed))
                    n.add((k, la))
                    a1.add(((l, ed), (k, la)))

                case 'charging_deadhead':
                    assert l in stations or k in stations, "That's weird asf"
                    # Case 1: deadhead (l, k) immediately
                    # Charge/stay there until time for trip
                    if k in stations:
                        n.add((l, ed))
                        n.add((k, ed + duration))
                        a2.add(((l,ed), (k, ed + duration)))
                        for t in range(ed, la - duration):
                            assert 0 <= t <= tau[-1], "That's weird asf"
                            a4.add(((k, t + duration),
                                    (k, t + duration + 1)))
                            n.add((k, t + duration))
                            n.add((k, t + duration + 1))

                    # Case 2: Charge/ Stay at l as long as possible
                    # Then deadhead for trip
                    if l in stations:
                        for t in range(ed, la - duration):
                            a4.add(((l, t), (l, t + 1)))
                            n.add((l, t))
                            n.add((l, t + 1))

                        n.add((l, la - duration))
                        n.add((k, la))
                        a2.add(((l, la - duration), (k, la)))

                case 'deadhead':
                    if l != k:
                        # Case 1: Do layover at k
                        n.add((l, ed))
                        n.add((k, ed + duration))
                        a2.add(((l,ed), (k, ed + duration)))
                        for t in range(ed, la - duration):
                            assert 0 <= t <= tau[-1], "That's weird asf"
                            a4.add(((k, t + duration),
                                    (k, t + duration + 1)))
                            n.add((k, t + duration))
                            n.add((k, t + duration + 1))
    
                        # Case 2: do layover at l
                        for t in range(ed, la - duration):
                            a4.add(((l, t), (l, t + 1)))
                            n.add((l, t))
                            n.add((l, t + 1))
    
                        n.add((l, la - duration))
                        n.add((k, la))
                        a2.add(((l, la - duration), (k, la)))
                    else: # Layover 
                        for t in range(ed, la):
                            a4.add(((l, t), (l, t + 1)))
                            n.add((l, t))
                            n.add((l, t + 1))

    # Also add waiting arcs at garages to preserve flow conservation
    for g in garages:
        for t in tau:
            n.add((g ,t))
            if t + 1 <= tau[-1]:
                a4.add(((g,t),(g,t+1)))
                n.add((g, t+1))

    u = list(terminal_stops)
    all_arcs = a1 | a2 | a3 | a4
    n = sorted(n, key=lambda x: (str(x[0]), x[1]))
    a1 = sorted(a1, key=lambda x: (x[0][1], x[1][1]))
    a2 = sorted(a2, key=lambda x: (x[0][1], x[1][1]))
    a3 = sorted(a3, key=lambda x: (x[0][1], x[1][1]))
    a4 = sorted(a4, key=lambda x: (x[0][1], x[1][1]))
    a = sorted(all_arcs, key=lambda x: (x[0][1], x[1][1]))
    s = list(stations) #includes garages

    return u, locs, n, a1, a2, a3, a4, a, s

def get_charging_params(data_root, deadheads):
    """Mu and theta."""
    trip_energy_path = str(data_root / 'filtered_data' / 'trips_energy.csv')
    trip_energy = pd.read_csv(trip_energy_path)
    theta = trip_energy.set_index("trip_id")["energy_kwh"].to_dict()

    mu = 2
    return theta, mu

def routing_data_cache(config: Config,
                       lat1: float, lon1: float,
                        lat2: float, lon2: float)->tuple[float, int]:
    """Prevent multiple calls to osrm."""
    key = (lat1, lon1, lat2, lon2)
    if key not in config.osrm_cache:
        raise AssertionError("Routing data not found in cache")

    return config.osrm_cache[key][:2]

def convert_time_to_discrete(config: Config, time: str|int|float,
                             time_type: str)->int:
    """
    Convert HH:MM:SS or SS to discrete value in tau.

    Parameters
    ----------
    config : Config
    time : str or int
        Time
    time_type : {'tod', 'duration'}
       Specifies how the time value should be interpreted.
       'tod' means time of day (absolute time).
       'duration' means a time interval (relative duration) in seconds.
    """
    if time_type == 'tod' and isinstance(time, str):
        h, m, s = map(int, time.split(':'))
        time_in_s = (h * 3600) + (m * 60) + s
        h, m, s = map(int, config.start_of_day.split(':'))
        start_time_in_s = (h * 3600) + (m * 60) + s
        return int(round((time_in_s - start_time_in_s)/
                         config.t_duration))

    elif time_type == 'duration' and (isinstance(time, int) or
                                      isinstance(time, float)):
        return int(round(time / config.t_duration))

    else:
        raise ValueError(f"Invalid combination of `time` and `time_type`. "
                         f"Got time='{time}' (type: {type(time).__name__}) and "
                         f"time_type='{time_type}'.")


def convert_to_mi(distance):
    """Convert a given distance from metres to miles."""
    return distance/1609.344

def load_cache(data_root: Path)->dict:
    """Load the osrm cache from a pickle file if it exists."""
    filepath = data_root / 'vsp_data' / 'vsp_osrm_cache.pkl'
    if filepath.exists():
        with filepath.open('rb') as f:
            return pickle.load(f)
    else:
        return {}
