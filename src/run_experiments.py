"""Experiment #2. Add trips to problem set to increase frequency of express routes."""
from pathlib import Path
import pandas as pd
import utils

# count frequency of route
# check for trips in route with more/less stops
#get headway between trip and next trip on the route
# if headway = x, increase trip frequency
# change trip start and end time such that
# time between trips = 75%x, 50%

def get_started(data_root: Path, service_id: int|None, test: bool,
                t_duration: int,
                full_charge_t: int, num_charge_pts: int):
    """Set the config params."""
    filtered_data_path = data_root/'filtered_data'
    routes_df = pd.read_pickle(filtered_data_path/'routes.pkl')
    trips_df = pd.read_pickle(filtered_data_path/'trips.pkl')
    stop_times_df = pd.read_pickle(filtered_data_path/'stop_times.pkl')

    # Filter data for problem set
    if service_id is not None:
        trips_df = trips_df[trips_df['service_id'] == service_id]
        stop_times_df =\
            stop_times_df[stop_times_df['trip_id'].isin(trips_df['trip_id'])]
        
    # Get a sample of trips for testing and set config params
    # Sample_trips is None if not test
    instance_config, sample_trips = utils.set_config(data_root,
                                               test,
                                               stop_times_df,
                                               t_duration,
                                               full_charge_t,
                                               num_charge_pts)

    return instance_config, sample_trips


def get_trip_headways(terminal_stops_df: pd.DataFrame,
                      trips_df: pd.DataFrame)->dict:
    """Get with headways to the next trip on the bus line.
    
    Note
    ----
    Since df1 and df have different lengths then we know that some routes 
    have different terminal stop pairs which makes sense intiuitively since
    both the 34A and 34B have the same route id in GTFS data
    but they have different terminal stops 
    
    df = trip_start_df
    df['terminal_stops'] =\
        df.apply(lambda row:
                 tuple(sorted([str(row['stop_id_first']),
                                   str(row['stop_id_last'])])), axis=1)
    df['terminal_stops'] = df['terminal_stops'].astype('string')
    df = df.drop_duplicates(subset='terminal_stops')\
        .drop(columns='terminal_stops')

    df1 = trip_start_df.groupby('route_id').agg({
    'trip_id': 'count'
    }).reset_index()
    """
    trip_start_df = pd.merge(terminal_stops_df, trips_df,
                             on='trip_id')

    trip_start_df = trip_start_df.sort_values(
        by=['route_id',
            'service_id',
            'departure_time_first'])

    trip_headways_df = (
        trip_start_df
        .groupby(['route_id', 'service_id'], group_keys=False)\
        .apply(get_group_headways)\
        .reset_index(drop=True)
    )

    trip_headways_df = trip_headways_df.set_index('trip_id', drop=True)
    return trip_headways_df['headway'].to_dict()

def get_group_headways(group: pd.DataFrame)->pd.DataFrame:
    """Get the headways in each route on each day of the week (service_id)."""
    group = group.sort_values('departure_time_first')
    next_trip_time = group['departure_time_first'].shift(-1)
    group['headway'] = next_trip_time - group['departure_time_first']
    return group

