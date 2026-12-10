"""Read the raw GTFS data. Drop columns and change data types."""
import argparse
import getpass
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neighbors import BallTree

def filter_data(data_root: Path, agency: str):
    """One function does it all."""
    raw_folder_path = data_root/ 'raw_data'
    filtered_folder_path = data_root /'filtered_data'
    os.makedirs(filtered_folder_path, exist_ok=True)

    '''BUS STOPS'''
    stops_file = raw_folder_path /'stops.txt'
    stops_df = pd.read_csv(stops_file)

    #columns=['stop_id', 'stop_code', 'stop_name', 'stop_lat', 'stop_lon',
    #         'location_type', 'parent_station', 'platform_code']
    stops_df.drop(columns=['stop_code',
                           'location_type',
                           'parent_station',
                           'platform_code'],
                  inplace=True)

    '''STOP TIMES'''
    # Save stop times, trips and calendar attributes to PD dataframes
    stopTimes_df = pd.read_csv(raw_folder_path / 'stop_times.txt')

    # columns = ['trip_id', 'arrival_time', 'departure_time', 'stop_id', 'stop_sequence',
    #            'pickup_type', 'drop_off_type', 'shape_dist_traveled', 'timepoint']
    stopTimes_df.drop(columns=['arrival_time',
                               'pickup_type',
                               'drop_off_type',
                               'timepoint'],
                  inplace=True)

    '''TRIPS'''
    trips_df = pd.read_csv(raw_folder_path / 'trips.txt')

    # ['trip_id', 'route_id', 'service_id', 'trip_headsign', 'direction_id',
    #  'block_id', 'shape_id']
    trips_df.drop(columns=['block_id',
                         'trip_headsign',
                         'direction_id'],
                  inplace=True)

    '''ROUTES'''
    routes_df = pd.read_csv(raw_folder_path /'routes.txt')

    # ['route_id', 'agency_id', 'route_short_name', 'route_long_name',
    #  'route_type', 'route_url', 'route_color']
    routes_df.drop(columns=['agency_id',
                            'route_url',
                            'route_short_name',
                            'route_color'], inplace=True)

    '''Remove light rail routes, trips and stops'''
    # By visual inspection determined that route_type 0 represents light rail routes
    # Need to be removed from the data
    mask = routes_df['route_type'] == 0
    removed_routes = routes_df.loc[mask, 'route_id'].to_list()
    routes_df = routes_df[~mask]
    routes_df.drop(columns=['route_type'], inplace=True)

    mask = trips_df['route_id'].isin(removed_routes)
    removed_trips = trips_df.loc[mask, 'trip_id'].to_list()
    trips_df = trips_df[~mask]

    mask = stopTimes_df['trip_id'].isin(removed_trips)
    stopTimes_df = stopTimes_df[~mask]

    mask = stops_df['stop_id'].isin(stopTimes_df['stop_id'])
    stops_df = stops_df[mask]

    ''' Interpret Service IDs'''
    # Strip the service id string and assign service ids containing
    # weekday or mtwh or tw - 0, weekday or mtwh - 1, weekday or f - 2, Saturday - 3, Sunday - 4
    # All other unique endings get a unique integer
    suffix = (trips_df['service_id']
              .str.rsplit('-')
              .str[-1]
              .str.strip()
              .str.lower())

    id_map = {'weekday':    [0, 1, 2],
              'mtwh':       [0, 1],
              'tw':         [0],
              'f' :         [2],
              'saturday':   [3],
              'sunday':     [4]}

    i = 5
    for s in suffix.unique():
        if s not in id_map:
            id_map[s] = [i]
            i += 1

    trips_df['service_id'] = suffix.map(id_map)
    trips_df = trips_df.explode('service_id')
    trips_df['service_id'] = trips_df['service_id'].astype(int)

    mask = trips_df['service_id'].isin([0, 1, 2, 3, 4])
    trips_df = trips_df[mask]

    '''GARAGES'''
    garages_df = pd.read_csv(raw_folder_path /'garages.csv')
    garages_df.drop(columns=['OBJECTID',
                             'Score',
                             'Match_addr',
                             'USER_Address'], inplace=True)
    garages_df = garages_df.rename(columns={'USER_Name': 'garage_name',
                                            'USER_Division': 'division',
                                            'IN_SingleLine': 'address',
                                            'Y': 'garage_lat',
                                            'X': 'garage_lon'})

    '''BUS TERMINALS'''
    terminals_df = pd.read_csv(raw_folder_path / 'bus_terminals.csv')
    # df also has park and ride locations, filter those out
    terminals_df = terminals_df[terminals_df["TYPE"] == "Terminal"]

    terminals_df.drop(columns=[ 'OBJECTID',
                                'TYPE',
                                'OWNER',
                                'OPERATOR',
                                'PARKING',
                                'TICKET_SEL',
                                'ORIG_FID',
                                'SE_ANNO_CA'], inplace=True)

    stations_df = match_terminals_stops(stops_df, terminals_df)

    ''' Save dataframes to pickle files'''
    ls = [(stops_df, 'stops.pkl'),
          (trips_df, 'trips.pkl'),
          (routes_df, 'routes.pkl'),
          (garages_df, 'garages.pkl'),
          (stations_df, 'stations.pkl'),
          (stopTimes_df, 'stop_times.pkl')]

    for df, file in ls:
        pd.DataFrame(df).to_pickle(filtered_folder_path/ file)

    return 0

def match_terminals_stops(stops_df: pd.DataFrame, terminals_df: pd.DataFrame,
                          precision: int= 6):
    """Necessary evil for NJT data to get potential charging stations."""
    terminals = terminals_df.copy()
    stops = stops_df.copy()

    terminals['stop_lat'] = terminals['LATITUDE'].round(precision)
    terminals['stop_lon'] = terminals['LONGITUDE'].round(precision)
    stops['stop_lat'] = stops['stop_lat'].round(precision)
    stops['stop_lon'] = stops['stop_lon'].round(precision)

    return nearest_match(stops_df, terminals_df)

def nearest_match(stops_df: pd.DataFrame, terminals_df: pd.DataFrame,
                  tolerance: int= 50):
    """If a stop is within a x metres radius of a terminal it's a station.

    Note
    ----
    when tolerance increased from 75 to 100,
    # of stations increased from 53 to 54

    when tolerance increased from 50 to 75,
    # of stations increased from 49 to 53
    """
    terminals_loc_rad = np.radians(terminals_df[['LATITUDE',
                                                 'LONGITUDE']].values)

    stops_loc_rad = np.radians(stops_df[['stop_lat',
                                         'stop_lon']].values)

    tree = BallTree(terminals_loc_rad, metric='haversine')
    dist_rad, _ = tree.query(stops_loc_rad, k=1) #don't need index of nearest
    dist_m = dist_rad[:, 0] * 6371000.0 #distance to closest neighbor in metres
    keep_index = stops_df.index[dist_m <= tolerance]
    stations_df = stops_df.loc[keep_index].copy().reset_index(drop=True)

    return stations_df


if __name__ == '__main__':
    user = getpass.getuser()

    parser = argparse.ArgumentParser()

    parser.add_argument('--transit_agency',
                        type = str,
                        choices=['NJT', 'NFTA'],
                        default ='NJT')

    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    data_root = Path(root_dir / f'{args.transit_agency}_Data')

    filter_data(data_root = data_root, agency = args.transit_agency)
