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

    if agency == 'NFTA':
        stops_df.drop(columns=['stop_code',
                           'wheelchair_boarding',
                           'platform_code'],
                  inplace=True)

    elif agency == 'NJT':
        stops_df.drop(columns=['stop_code',
                           'stop_desc',
                           'zone_id'],
                  inplace=True)


    '''STOP TIMES'''
    # Save stop times, trips and calendar attributes to PD dataframes
    stopTimes_df = pd.read_csv(raw_folder_path / 'stop_times.txt')

    if agency == 'NFTA':
        stopTimes_df.drop(columns=['arrival_time',
                               'stop_headsign',
                               'timepoint'],
                      inplace=True) #max time is 25:30:00
    elif agency == 'NJT':
        stopTimes_df.drop(columns=['arrival_time',
                               'pickup_type',
                               'drop_off_type'],
                      inplace=True) #max time is 29:10:00

    '''TRIPS'''
    trips_df = pd.read_csv(raw_folder_path / 'trips.txt')
    if agency == 'NFTA':
        trips_df.drop(['block_id',
                   'shape_id',
                   'wheelchair_accessible',
                   'trip_headsign',
                   'direction_id',
                   'bikes_allowed'],
                  axis=1, inplace=True)
    elif agency == 'NJT':
        trips_df.drop(['block_id',
                        'trip_headsign',
                        'direction_id'],
                  axis=1, inplace=True)

    '''ROUTES'''
    routes_df = pd.read_csv(raw_folder_path /'routes.txt')

    if agency == 'NFTA':
        routes_df.drop(columns=['agency_id',
                                'route_short_name',
                                'route_url',
                                'route_desc',
                                'route_type',
                                'route_color',
                                'route_text_color',
                                'route_sort_order'], inplace=True)

    elif agency == 'NJT':
        routes_df.drop(columns=['agency_id',
                                'route_url',
                                'route_type',
                                'route_long_name',
                                'route_color'], inplace=True)

    '''GARAGES'''
    if agency == 'NFTA':
        garage_data = \
            {'garage_name': 
                ['Babcock', 'Cold Spring', 'Frontier'],
             'garage_lat':
                [42.88253415073275, 42.91700531260987, 42.95976958849424],
             'garage_lon':
                [-78.82490047425563, -78.8613543421339, -78.89084040701435]}
        garages_df = pd.DataFrame(garage_data)

    if agency=='NJT':
        # garages were already snapped to nearest road?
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
    if agency=='NJT':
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

    # after matching stations to the original location of bus terminals
    # rename columns so the snapped to road locations is used in osm stuff
    terminals_df = terminals_df.rename(columns={'NEAR_Y': 'LATITUDE',
                                                'NEAR_X': 'LONGITUDE',
                                                'LATITUDE': 'og_lat',
                                                'LONGITUDE': 'og_lon'})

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

    data_root = Path(f'{args.transit_agency}_Data')

    filter_data(data_root = data_root, agency = args.transit_agency)
