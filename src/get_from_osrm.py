"""Get route, distance and duration for deadhead trips."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from config import Config
import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from sklearn.metrics.pairwise import haversine_distances 
from threading import local
from rich.progress import (track, Progress, TextColumn, BarColumn, 
                           MofNCompleteColumn, TimeElapsedColumn)
import time
from prepare_data import Parameters
import utils

'''Note: GTFS and OSRM expects coordinates in WGS84 format (latitude, longitude)'''

# Create sessions
thread_local = local()
def get_osrm_session():
    """Return a requests session owned by the current worker thread."""
    session = getattr(thread_local, 'session', None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=1, pool_maxsize=1)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        thread_local.session = session
    return session

# Data Handling
def save_raw_osrm_results(pickle_path: Path, results: dict| list):
    """Safely write batch of results to a pickle file."""
    tmp = str(pickle_path) + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(results, f)
    Path(tmp).replace(pickle_path)


def save_batch(batch: dict, raw_dir: Path, n: int):
    """Save one batch of results in two files."""
    save_raw_osrm_results(raw_dir / f'raw_{n:03d}.pkl', batch)
    save_raw_osrm_results(raw_dir / f'keys_{n:03d}.pkl', list(batch.keys()))


def load_completed(osrm_raw_dir: Path)->set:
    """Return set of all keys that already have saved results.
    
    Note:
    - saved the keys separately to avoid having to load the data again
    """
    done = set()
    for keys_ls in sorted(osrm_raw_dir.glob('keys_*.pkl')):
        with open(keys_ls, 'rb') as f:
            done.update(pickle.load(f))
    return done


def get_batch_num(osrm_raw_dir: Path)->int:
    """Return the number to use for next batch file."""
    return len(list(osrm_raw_dir.glob('raw_*.pkl')))


def create_keys(stops_df: pd.DataFrame, garages_df: pd.DataFrame)\
    ->dict[tuple[float, float, float, float], tuple[str|int, str|int]]:
    """Get the lat,lon pairs to lookup on osrm.

    Parameters
    ----------
    config : Config
        Has attribute on timesteps duration to convert from s to timesteps
    stops_df : pd.DataFrame
    garages: pd.DataFrame
    """
    keys = {}

    # ----- Deadhead Pairs --------------------------------------
    terminal_stops = stops_df['stop_id'].unique().tolist()
    stop_locations = stops_df.set_index('stop_id').to_dict(orient='index')
    stop_pairs = [(n, m) for n in terminal_stops for m in terminal_stops]
        
    for n, m in stop_pairs:
        if n == m:
            continue

        lat1, lon1 = stop_locations[n]['stop_lat'], stop_locations[n]['stop_lon']
        lat2, lon2 = stop_locations[m]['stop_lat'], stop_locations[m]['stop_lon']

        keys[(lat1, lon1, lat2, lon2)] = (n, m)

    # ---- Pull out, Pull in Pairs --------------------------------
    grg_stop_df = pd.merge(stops_df,
                           garages_df[['garage_name', 'garage_lat',
                                       'garage_lon']],
                           how='cross')
    grg_stop_locations = grg_stop_df.set_index(['stop_id', 'garage_name']
                                               ).to_dict(orient='index')
    grg_stop_pairs = list(grg_stop_locations)

    for (n, m) in grg_stop_pairs:
        paired_data = grg_stop_locations[(n, m)]
        lat1, lon1 = paired_data['stop_lat'], paired_data['stop_lon']
        lat2, lon2 = paired_data['garage_lat'], paired_data['garage_lon']

        keys[(lat1, lon1, lat2, lon2)] = (n, m) #pull in
        keys[(lat2, lon2, lat1, lon1)] = (m, n) #pull out

    # 514500 keys
    return keys


## Main
def get_raw_osrm_results(keys: list[tuple[float, float, float, float]],
                         osrm_raw_dir: Path):
    """Create and save raw results of osrm requests."""
    #-------------- Load raw results already saved ------------------------
    done = load_completed(osrm_raw_dir)
    todo = [k for k in keys if k not in done]
    print(f"{len(keys)} unique keys "
          f"{len(done)} already done "
          f"{len(todo)} to request")
    
    if not todo:
        return

    batch_num = get_batch_num(osrm_raw_dir) # number of first batch in this run
    results = {} # batch of finished routes
    failed = []
    
    max_workers = 24

    with Progress(TextColumn('OSRM routes'), BarColumn(), MofNCompleteColumn(),
        TextColumn('[red]failed: {task.fields[failed]}'), TimeElapsedColumn()
    ) as progress:

        task = progress.add_task('routes',
                                 total=len(keys),
                                 completed=len(keys) - len(todo),
                                 failed=0)
        
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            # queues max_workers * 2 jobs at a time
            futures = {}
            todo_iter = iter(todo)

            # Keep only a small queue of requests
            # avoid overwhelming local routing service
            for _ in range(min(len(todo), max_workers * 2)):
                key = next(todo_iter)
                future = ex.submit(get_from_osrm, *key)
                futures[future] = key

            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    key = futures.pop(future)
                    try:
                        res = future.result() # re-raise any errors from thread
                        results[key] = res #main thread saves result
                    except requests.ConnectionError as e:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(
                            f"Could not connect to OSRM {e}"
                        ) from e
                    except Exception as e:
                        failed.append(key)
                        progress.console.print(f"FAILED {key}: {e}")

                    progress.update(task, advance=1, failed=len(failed))
                    if len(results) >= 10000: 
                            save_batch(results, osrm_raw_dir, batch_num)
                            batch_num += 1
                            results = {} #empty out after saving to save memory

                    next_key = next(todo_iter, None)
                    if next_key is not None:
                        next_future = ex.submit(get_from_osrm, *next_key)
                        futures[next_future] = next_key

        # Finally save remaining data (< 10000)
        save_batch(results, osrm_raw_dir, batch_num)

    return 0


def get_from_osrm(lat1: float, lon1: float, lat2: float, lon2: float,
                  allow_reverse: bool = True):
    """Return distance and driving duration using open street maps api."""
    osrm_url='http://localhost:5000/route/v1/driving'
    session = get_osrm_session()

    key = f'{lon1},{lat1};{lon2},{lat2}'
    url = f'{osrm_url}/{key}'
    params1 = {'overview': 'full',
            'geometries': 'geojson',
            'steps': 'false', 
            'alternatives': 'false',
            'annotations': 'distance,duration'}
    to = (3, 15) #timeout

    # RETRY with 50m radius
    params2 = params1.copy()
    params2['radiuses'] = '50;50'
    
    # RETRY with points snapped to 2nd nearest location
    params3 = params1.copy()
    params3['hints'] = None
    nearest_url = 'http://localhost:5000/nearest/v1/driving'
    
    attempts = [params1, params2, params3]
    last_error = 'Some error occurred'
    for attempt, params in enumerate(attempts):
        response = None
        if 'hints' in params:
            near = []
            for lat, lon in ((lat1, lon1), (lat2, lon2)):
                r = session.get(f'{nearest_url}/{lon},{lat}',
                                    params={'number': 2},
                                    timeout=to).json()
                near.append(r['waypoints'])
                                                                
            # check for alternative roads 
            if len(near) < 2:
                continue
            a, b = near[0][1], near[1][1]
            (a_lon, a_lat), (b_lon, b_lat) = a['location'], b['location'] 
            url = (f"{osrm_url}/{a_lon:.6f},{a_lat:.6f};{b_lon:.6f},{b_lat:.6f}")
            params['hints'] = f"{a['hint']};{b['hint']}"

        for connection_attempt in range(2):
            try:
                response = session.get(url, params=params, timeout=to)
                if response.status_code >= 500:
                    # > 500 means server trouble, go to except
                    response.raise_for_status()
                break # otherwise stop retrying, server returned a response
            except requests.RequestException as e:
                if connection_attempt == 1:
                    raise requests.RequestException(
                        f"Connection failure: {e}"
                    ) from e
                time.sleep(2 ** connection_attempt)
        
        try:
            data = response.json()
        except ValueError as e:
            raise RuntimeError(
                f"OSRM returned non-JSON reply for {key} | " 
                "Status {response.status_code})"
            ) from e

        code = data.get('code')

        if code == 'Ok' and data.get('routes'):
            route = data['routes'][0]
            annotations = route['legs'][0]['annotation']
            break

        last_error = data.get('message') or code or last_error
        if attempt < len(attempts) - 1:
            time.sleep(1)
    else:
        # CHECK if points are just too close
        key = np.radians([[lat1, lon1], [lat2, lon2]])
        dist = haversine_distances(key)[0, 1] * 6371000
        if dist < 100:
            return {'coords' : [(lon1, lat1), (lon2, lat2)],
                    'seg_dist': [dist],
                    'seg_dur' : [dist/6], #assume 6m/s speed
                    'total_dist': dist,
                    'total_dur' : 0}
        
        raise RuntimeError(
                f"OSRM did not return a route after {len(attempts)} attempts: "
                f"{last_error}"
        )

    coords = [tuple(c) for c in route['geometry']['coordinates']]
    result = {'coords' : coords,
              'seg_dist' : annotations['distance'],
              'seg_dur' : annotations['duration'],
              'total_dist': route['distance'],
              'total_dur' : route['duration'],
            }

    return result

## Results Handling
def save_processed_results(config: Config, osrm_raw_dir: Path, 
                           data_root: Path, keys: dict):
    """After the routing data has been cached, save it to a pickle file."""
    schema = pa.schema([
        pa.field('batch', pa.int64()),
        pa.field('route_id', pa.int64()),
        pa.field('from', pa.string()),
        pa.field('to', pa.string()),
        pa.field('point_seq', pa.int64()),
        pa.field('lat', pa.float64()),
        pa.field('lon', pa.float64()),
        pa.field('shape_dist_traveled', pa.float64()),
        pa.field('shape_time_traveled', pa.float64()),
        pa.field('speed', pa.float64())
    ])
    
    osrm_cache = {}
    next_id = 0
    save_path = data_root/ 'filtered_data' / 'deadhead_route_segments'
    
    # Loop over key files
    files = sorted(osrm_raw_dir.glob('keys_*.pkl'))
    for key_file_name in track(files,
        description='Processing batch of data',
        total=len(files)):
        n = key_file_name.stem.split('_')[1]
        with open(osrm_raw_dir / f'raw_{n}.pkl', 'rb') as f:
            batch = pickle.load(f)

        if not batch:
            continue

        tables = []
        for route_id, (key, res) in enumerate(batch.items()):
            c = np.asarray(res['coords'])
            d = np.asarray(res['seg_dist'], dtype=float)
            t = np.asarray(res['seg_dur'], dtype=float)
            
            if len(c) > 2:
                # remove redundant coordinates/segments
                redundant = (t == 0)
                # redundant[i] -> segment i joins c[i] and c[i+1]
    
                keep_c = np.ones(len(c), dtype=bool)
                # drop the coord ending each bad segment
                keep_c[1:] = ~redundant
                # protect the last coord, in case of a duplicate
                # drop the coord starting the last segment instead                        
                if redundant[-1]:                                 
                    keep_c[-1] = True
                    keep_c[-2] = False                      
                
                c = c[keep_c]
                d = d[~redundant]
                t = t[~redundant]
            
            assert len(c) == len(d) + 1 == len(t) + 1

            # speed[i] = speed of segment arriving at i
            # cumulative distance/time at the END point of each segment
            zero = np.zeros(1)
            cum_d = np.concatenate([zero, np.cumsum(d)])
            cum_t = np.concatenate([zero, np.cumsum(t)])
            
            speed = np.divide(d, t, 
                              out=np.full_like(d, np.nan), 
                              where=t > 0)
            
            #edgecase
            #len(c) == 2, coords are super close
            #dist and time are very small
            #in energy calculation we'll set theta == 0
            if len(c) == 2 and t[0] == 0.0:
                speed[0] = 0
                
            assert np.all(np.isfinite(speed))
            
            # when cum_dist = 0, speed = same speed as first speed
            speed = np.concatenate([speed[:1], speed])
                       
            n_points = len(c)  # = len(d) + 1
            fro, to = keys[key]

            tables.append(pa.table({
                'batch': np.full(n_points, int(n)),
                'route_id': np.full(n_points, route_id),
                'from': [str(fro)] * n_points,
                'to': [str(to)] * n_points,
                'point_seq': np.arange(n_points),
                'lat': c[:, 1],
                'lon': c[:, 0],
                'shape_dist_traveled': cum_d,
                'shape_time_traveled': cum_t,
                'speed': speed,
            }))

            dur = utils.convert_time_to_discrete(config,
                                               res['total_dur'],
                                               'duration')
            dist = utils.convert_to_mi(res['total_dist'])
            osrm_cache[key] = (dist, dur)

        # Write once per batch
        pq.write_to_dataset(
            pa.concat_tables(tables),
            root_path=save_path,
            partition_cols=['batch'],
            schema=schema,
            compression='zstd',
            existing_data_behavior='delete_matching'
        )

        next_id += len(batch)

    cache_filepath = data_root / 'vsp_data' / 'vsp_osrm_cache.pkl'
    with cache_filepath.open('wb') as f:
        pickle.dump(osrm_cache, f)
    
    return 0

def main(data_root: Path):
    """Main logic."""
    osrm_raw_root = data_root / 'vsp_data' / 'osrm_raw_data'
    osrm_raw_root.mkdir(parents=True, exist_ok=True)

    params = Parameters(data_root = data_root,
                            service_id = None,
                            partition = None)

    keys = create_keys(params.stops_df, params.garages_df)
    # save results in batches
    get_raw_osrm_results(keys, osrm_raw_root)
    # save osrm_cache and the segments dfs
    save_processed_results(params.config, osrm_raw_root, data_root, keys)

if __name__ == "__main__":
    ROOT = Path(__file__).parent.parent
    data_root = ROOT / 'NJT_Data'

    main(data_root)
