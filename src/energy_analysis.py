import arcpy
from collections import defaultdict
import math
import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from rasterio.warp import transform
from rasterio.crs import CRS
from rich.progress import (Progress, TextColumn, BarColumn,
                           MofNCompleteColumn, TimeElapsedColumn)
from scipy.ndimage import gaussian_filter1d
import shapely
from shapely.ops import nearest_points
from sklearn.metrics.pairwise import haversine_distances

from config import GIS_PROJECTS_DIR

'''Arcpy env settings'''
project_name ='DEM_unification'
project_gdb = GIS_PROJECTS_DIR / project_name / f'{project_name}.gdb'
arcpy.env.workspace = project_gdb
arcpy.env.overwriteOutput = False
target_sr = arcpy.SpatialReference('NAD 1983 UTM Zone 18N')

'''Helper function to interpolate the route points' elevation so that slope is taken for points <10m apart'''
def interpolate_3d_line(x: np.ndarray, y: np.ndarray,
                        m: np.ndarray, z: np.ndarray,
                        spacing: float):
    """
    Interpolate the elevation and time traveled of points that are evenly spaced along each line segment
    Parameters
    ----------
    (N,) arrays

    Returns
    -------
    (M, 3) array of points at <= `spacing` metres apart
    Includes the start and end points.
    """
    total_len = m[-1]

    # Target cumulative distance to evaluate points
    # 0, spacing, 2*spacing ... total_len
    target_dist = np.arange(0, total_len, spacing)
    if target_dist[-1] < total_len:
        target_dist = np.append(target_dist, total_len)  # ensure endpoint

    # Interpolate X, Y, Z independently against cumulative distance
    out_x = np.interp(target_dist, m, x)
    out_y = np.interp(target_dist, m, y)
    out_z = np.interp(target_dist, m, z)

    return np.column_stack([out_x, out_y, out_z]), target_dist

def compute_slopes(pts_xyz: np.ndarray, cum_dist: np.ndarray):
    """
    Parameters
    ----------
    pts_xyz  (M, 3)
        Given XYZ points on a single line
    cum_dist (M,)
        Located at cum_dist along the line

    Returns
    -------
    segment_lengths  (M,)
        horizontal length of outgoing segment (0 for last point)
    slopes    (M,)
        smoothed slope % of outgoing segment  (NaN for last point)
    """
    dx = np.diff(cum_dist)  # (M-1,)
    dz = np.diff(pts_xyz[:, 2]) # (M-1,)

    if len(dz) != len(dx):
        raise RuntimeError("something's wrong")

    # There's only point on this lne
    if pts_xyz.shape[0] < 2:
        raise RuntimeError("Something went wrong when getting segments")

    if not np.all(np.isfinite(pts_xyz)):
        raise ValueError("pts_xyz contains NaN or Inf values")

    if not np.all(np.isfinite(cum_dist)):
        raise ValueError("cum_dist contains NaN or Inf values")

    # Special case: exactly two points => one segment
    if len(pts_xyz) == 2:
        dx = cum_dist[1] - cum_dist[0]
        dz = dz[0]

        slope = (dz / dx) * 100.0

        segment_lengths = np.array([dx, 0.0], dtype=float)
        slopes = np.array([slope, np.nan], dtype=float)
        return segment_lengths, slopes

    # Mask short or implausible segments
    with np.errstate(invalid='ignore', divide='ignore'):
        slopes = np.where(dx > 0, (dz / dx) * 100.0, np.nan) #(M-1,)

    # distance too short to meaningfully infer slope
    slopes = np.where(dx < 5, 0, slopes)
    # slope is too high, use smoothing to fix
    slopes = np.where(np.abs(slopes) > 30, np.nan, slopes)

    # Use local median of neighbors to fill missing values or value where slope is too high
    processed_slopes = slopes.copy()
    nan_idx = np.where(np.isnan(slopes))[0]
    for i in (nan_idx if nan_idx.size > 0 else []):
        lo = max(0, i - 2)
        hi = min(len(slopes), i + 3)
        neighbors = slopes[lo:hi]
        valid = neighbors[~np.isnan(neighbors)]
        processed_slopes[i] = (float(np.median(valid))
                               if valid.size > 0 else 0.0)

    # Use Gaussian smoothing along the route to reduce noise
    # sigma is sd of the Gaussian distribution.
    smoothed_slopes = processed_slopes
    if len(processed_slopes) >= 3:  # at least one point between the endpoints
        smoothed_slopes = gaussian_filter1d(processed_slopes, sigma=2.0)

    # The last point does not have a downstream segment
    # so slope value is nan, segment length is 0
    dx = np.append(dx, 0.0)
    slopes = np.append(smoothed_slopes, np.nan)

    return dx, slopes

'''Helper function to get the trip's energy '''
params = {
    'mass_kg': 14905 + 4000,  # vehicle mass plus assumed passenger load
    'gravity_mps2': 9.8,
    'rolling_resistance': 0.0085,
    'air_density_kgpm3': 1.25,
    'frontal_area_m2': 8,
    'drag_coefficient': 0.7,
    'drivetrain_efficiency': 0.85,
    'regen_efficiency': 0.65,
    'auxiliary_power_w': 8000,
}

def calc_trip_energy(df: pd.DataFrame)->float:
    """Calculate trip energy from route-point segments and stop-to-stop speed data.

    Parameters
    ----------
    df : pd.DataFrame
        columns = ['pt_order', 'x', 'y', 'z', 'seg_slope_pct', 'segment_len', 'cum_dist', 'speed']
    """
    # this happily removes records for a few points that have cum_dist traveled beyond the max cum distance listed in the stop_times.txt gtfs file
    # potentially due to 1. route shape extending slightly beyond the last stop
    # 2. rounding errors across many calculations

    energy_df = df[
        df['segment_len'].gt(0)
        & df['seg_slope_pct'].notna()
        & df['speed'].notna()
        & df['speed'].gt(0)
    ].copy()

    if energy_df.empty:
        return 0

    energy_df = energy_df.sort_values('pt_order').reset_index(drop=True)

    f_air = (
        0.5 * params['air_density_kgpm3'] * params['frontal_area_m2']
        * params['drag_coefficient'] * energy_df['speed'].pow(2)
    )

    theta = np.arctan(energy_df['seg_slope_pct'] / 100)
    f_grade = params['mass_kg'] * params['gravity_mps2'] * np.sin(theta)
    f_rolling = (
        params['rolling_resistance'] * params['mass_kg']
        * params['gravity_mps2'] * np.cos(theta)
    )

    energy_df['dt_s'] = energy_df['segment_len'] / energy_df['speed']
    f_acceleration = params['mass_kg'] * energy_df['speed'].diff().fillna(0) / energy_df['dt_s']

    F = f_air + f_grade + f_rolling + f_acceleration
    energy_df['m_power_w'] = F * energy_df['speed']

    energy_df['pwr_consumption_w'] = np.where(
        energy_df['m_power_w'] >= 0,
        (energy_df['m_power_w'] / params['drivetrain_efficiency']) + params['auxiliary_power_w'],
        (energy_df['m_power_w'] * params['regen_efficiency']) + params['auxiliary_power_w']
    )

    energy_df['dt_hr'] = energy_df['segment_len'] / energy_df['speed'] / 3600
    energy_df['energy_kwh'] = energy_df['pwr_consumption_w'] * energy_df['dt_hr'] / 1000

    trip_energy_total = energy_df['energy_kwh'].sum()

    return trip_energy_total

'''Calculate energy consumed on trips'''
#initialize paths
data_root = Path('NJT_Data')
route_features = str(project_gdb / 'routeFeaturesProjected')
filtered_data_root = data_root / 'filtered_data'
gtfs_data_root = data_root / 'raw_data'

#Create schema to save route data
route_slope_schema = pa.schema([
    pa.field('shape_id', pa.int32(), nullable=False),
    pa.field('pt_order', pa.int32(), nullable=False),
    pa.field('x', pa.float64(), nullable=False),
    pa.field('y', pa.float64(), nullable=False),
    pa.field('z', pa.float64(), nullable=False),
    pa.field('seg_slope_pct', pa.float64(), nullable=True),  # nullable: first pt has no predecessor
    pa.field('segment_len', pa.float64(), nullable=False),
    pa.field('cum_dist', pa.float64(), nullable=False),
])

# Join stops in stop times to shapes and save to csv
trips_df = pd.read_pickle(filtered_data_root / 'trips.pkl')
stops_df = pd.read_pickle(filtered_data_root / 'stops.pkl')
df = pd.read_pickle(filtered_data_root / 'stop_times.pkl')
df = df.merge(trips_df[['trip_id', 'shape_id']], 
              on='trip_id', how='left')
df = df.merge(stops_df[['stop_id', 'stop_lat', 'stop_lon']], 
              on='stop_id', how='left')

dtype_map = {
    'int64': 'INTEGER',
    'float64': 'DOUBLE',
    'str': 'TEXT',
}

#Create a feature class with the stops including attribute such as trip_id, shape_id and route_id\
#1,771,413 stops
stops_layer_wgs = str(project_gdb / 'stops')
arcpy.management.CreateFeatureclass(
    out_path=project_gdb,
    out_name='stops',
    geometry_type='POINT',
    spatial_reference=arcpy.SpatialReference(4326)
)

# Add attribute fields
attr_cols = [c for c in df.columns if c not in ('stop_lon', 'stop_lat')]
for col in attr_cols:
    field_type = dtype_map.get(str(df[col].dtype))
    arcpy.management.AddField(in_table=stops_layer_wgs,
                                field_name=col,
                                field_type = field_type)

# Insert rows
fields = ['SHAPE@XY'] + attr_cols
with arcpy.da.InsertCursor(stops_layer_wgs, fields) as cursor:
    for row in df.itertuples(index=False):
        point = arcpy.Point(row.stop_lon, row.stop_lat)
        geom = arcpy.PointGeometry(point, 
                spatial_reference=arcpy.SpatialReference(4326))
        attrs = [getattr(row, c) for c in attr_cols]
        cursor.insertRow([geom] + attrs)

#Project stops to the target sr
stops_layer = str(project_gdb / 'stops_projected')
arcpy.management.Project(in_dataset = stops_layer_wgs,
                            out_dataset = stops_layer,
                            out_coor_system = target_sr)

#Create routes from route features to give the route feature vertices m-values
#(distance along the lines)
NJT_routes = project_gdb / 'NJT_routes'
arcpy.lr.CreateRoutes(in_line_features = route_features,
                          route_id_field = 'shape_id',
                          out_feature_class = NJT_routes)

#1. Extract shape polyline vertices as points
#2. Add field with point type to differentiate them from the bus stops 
#46,839,524 vertices in point feature class
#relevant columns: ['OBJECTID', 'Shape', 'shape_id', 'route_id', 'ORIG_FID']
# <2 minutes
shape_points_layer = str(project_gdb / 'shape_points')
arcpy.management.FeatureVerticesToPoints(
    in_features=NJT_routes,
    out_feature_class=shape_points_layer,
    point_location='ALL'  # every vertex, not just endpoints
)

arcpy.management.AddField(shape_points_layer, 
                          'pt_type', 
                          'TEXT', 
                          field_length=20)
arcpy.management.CalculateField(shape_points_layer, 
                                'pt_type', 
                                '"route_vertex"', 
                                'PYTHON3')

#Save route vertices as a dict mapped to a shapely LineString 
#(sequence of coordinates)
vertices = defaultdict(list)
fields = ['shape_id', 'SHAPE@X', 'SHAPE@Y']

with arcpy.da.SearchCursor(shape_points_layer, fields) as cur:
    for shape_id, x, y in cur:
        vertices[shape_id].append((x, y))

shapes = {shape_id: shapely.geometry.LineString(coords) 
          for shape_id, coords in vertices.items()}

#Save bus stops to list as a tuple of stop_id, shape_id, x in m, y in m
bus_stops = []
fields = ['stop_id', 'shape_id', 'SHAPE@X', 'SHAPE@Y']
with arcpy.da.SearchCursor(stops_layer, fields) as cur:
    for row in cur:
        bus_stops.append(row)

#Snap bus stops to the route line and create a feature class from the stopped points
#route.project(pt) - gets the distance along the line to the nearest point to pt
#route.interpolate() - turns that back to an XY coordinate
# <4 minutes
snapped_stops_layer = project_gdb / 'bus_stops_snapped'

snapped = []
for stop_id, shape_id, x, y in bus_stops:
    shape_vertices = shapes.get(str(shape_id))
    if shape_vertices is None:
        raise RuntimeError("There's supposed to be a shape with this shape_id")
    pt = shapely.geometry.Point(x, y)
    dist_along = shape_vertices.project(pt)
    snapped_pt = shape_vertices.interpolate(dist_along)  # closest point on line
    snapped.append((stop_id, shape_id, snapped_pt.x, snapped_pt.y, dist_along))

arcpy.management.CreateFeatureclass(
out_path=project_gdb,
out_name='bus_stops_snapped',
geometry_type='POINT',
has_m = 'ENABLED',
has_z = 'ENABLED',
spatial_reference=target_sr
)

arcpy.management.AddField(snapped_stops_layer, 'stop_id', 'INTEGER')
arcpy.management.AddField(snapped_stops_layer, 'shape_id', 'INTEGER')

with arcpy.da.InsertCursor(snapped_stops_layer, 
                           ['stop_id', 'shape_id', 'SHAPE@']) as cur:
    for stop_id, shape_id, x, y, dist_along in snapped:
        pt = arcpy.Point(x, y, None, dist_along)
        geom = arcpy.PointGeometry(pt, target_sr, has_m=True)
        cur.insertRow([stop_id, shape_id, geom])

arcpy.management.AddField(snapped_stops_layer, 
                          'pt_type', 
                          'TEXT', 
                          field_length=20)

arcpy.management.CalculateField(in_table = snapped_stops_layer,
                                field = 'pt_type',
                                expression = '"bus_stop"',
                                expression_type = 'PYTHON3')

#Add polyline vertices and bus stops snapped to polyline to the same feature class
# <1 minute
all_shape_points = str(project_gdb / 'shape_points_n_stops')
arcpy.management.Merge(
    inputs=[shape_points_layer, snapped_stops_layer],
    output=all_shape_points
)

#Get elevation for the points along the route
arcpy.env.outputMFlag = "Enabled"
shape_points_3d = str(project_gdb / 'shape_points_w_elevation')
dem_raster = str(project_gdb / 'NJT_serviceArea_DEM')
arcpy.ddd.InterpolateShape(
    in_surface = dem_raster,
    in_feature_class = all_shape_points,
    out_feature_class = shape_points_3d,
    method = 'BILINEAR'
)

#Get all records into a panda df (direct methods might exclude z and m values)
fields = ['SHAPE@X', 'SHAPE@Y', 'SHAPE@M', 'SHAPE@Z', 'shape_id']
rows=[]
with arcpy.da.SearchCursor(shape_points_3d, fields) as cursor:
    for row in cursor:
        rows.append(row)

og_shape_df = pd.DataFrame(rows, columns=['x','y','m','z','shape_id'])
# Sort by shape_id, then m within each group
og_shape_df = og_shape_df.sort_values(['shape_id', 'm']).drop_duplicates().reset_index(drop=True)
grouped = og_shape_df.groupby('shape_id')

#1. Project coords from NAD 1983 UTM Zone 18N to WGS84
#2. Use WGS84 coords for interpolation of x, y and z values
#3. Store data to a parquet
source_crs = CRS.from_wkt(target_sr.exportToString())
target_crs = CRS.from_string('EPSG:4326')

save_path = filtered_data_root / 'NJT_shape_slopes'
with Progress(TextColumn('Shapes'),
              BarColumn(),
              MofNCompleteColumn(),
              TimeElapsedColumn()
) as progress:
    task = progress.add_task("Processing shapes", total=len(grouped))
    for shape_id, group in grouped:
        coords = group[['x', 'y', 'm', 'z']].to_numpy() # N X 4
        x, y = transform(source_crs, target_crs, coords[:, 0], coords[:, 1])
        x, y = np.asarray(x), np.asarray(y)
        m, z = coords[:, 2], coords[:, 3]

        pts_xyz, cum_dist = interpolate_3d_line(x, y, m, z,
                                                spacing=10.0)
        segment_lengths, pct_slope = compute_slopes(pts_xyz, cum_dist)

        n_points = len(pts_xyz)
        data_chunk = pd.DataFrame({
            'shape_id': np.full(len(pts_xyz), shape_id),
            'pt_order': np.arange(len(pts_xyz)),
            'x': pts_xyz[:, 0],
            'y': pts_xyz[:, 1],
            'z': pts_xyz[:, 2],
            'seg_slope_pct': pct_slope,
            'segment_len': segment_lengths,
            'cum_dist': cum_dist
        })

        # Write this route immediately so it doesn't accumulate in RAM
        table = pa.Table.from_pandas(data_chunk, route_slope_schema, preserve_index=False)
        pq.write_to_dataset(table,
                            root_path=save_path,
                            partition_cols=['shape_id'],
                            existing_data_behavior='delete_matching')

        progress.advance(task)

#Use trips df to calculate average speed on route segments between stops BY TRIP (not shape)
def time_to_s(time_str):
    h, m, s = map(int, time_str.split(':'))
    return (h * 3600) + (m * 60) + s

df['dep_sec'] = df['departure_time'].apply(time_to_s)
# Convert distance traveled from miles to metres
df['shape_dist_traveled'] = df['shape_dist_traveled'] * 1609.344
# Within each trip get the distance and time between each stop
df = df.sort_values(['trip_id', 'stop_sequence']).reset_index(drop=True)
g = df.groupby('trip_id')
df['dist_diff'] = g['shape_dist_traveled'].diff()
df['time_diff'] = g['dep_sec'].diff()
valid = (df['time_diff'] > 0) & (df['dist_diff'] >= 0)
# Calculate avg speed between stops on the route v = d/t
df['speed'] = (df['dist_diff'] / df['time_diff']).where(valid)
df = df[['trip_id','shape_dist_traveled','stop_sequence','speed']]
# rename column to make merge easier
df.rename(columns={'shape_dist_traveled':'cum_dist'}, inplace=True)
#group by trip to make individual trip energy calculation possible
trip_groups = df.groupby('trip_id')
shape_lookup = trips_df.set_index('trip_id')['shape_id'].to_dict()

out_path = filtered_data_root / 'njt_trips_energy.csv'
with Progress(TextColumn('Shapes'),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn()
) as progress:
    results=[]
    for trip_id, stops in trip_groups:
        #speed on first segment is the same before first stop
        stops.iloc[0, stops.columns.get_loc('speed')] = stops['speed'].iloc[1]
        shape_id = shape_lookup[trip_id]
        slope_df = pd.read_parquet(save_path, filters=[('shape_id', '=', shape_id)])
        slope_df = slope_df.sort_values(by=['cum_dist'])
        slope_df = pd.merge_asof(
            slope_df,
            stops[['cum_dist', 'speed']],
            on='cum_dist',
            direction='forward'
        )
        energy = calc_trip_energy(slope_df)
        results.append({'trip_id': trip_id,
                        'energy_consumption' : energy})

results_df = pd.DataFrame(results, columns=['trip_id', 'energy_consumption'])
results_df.to_csv(out_path, index=False)

'''GET SLOPE AND ENERGY VALUES FOR DEADHEAD TRIPS'''
raster_img = GIS_PROJECTS_DIR / 'DEM_unification' / 'NJT_serviceArea_DEM.tif'
pq_path = filtered_data_root / 'deadhead_route_segments'

target_crs = CRS.from_wkt(target_sr.exportToString())
source_crs = CRS.from_string('EPSG:4326')

#1. convert points from WGS84 to NAD1983
#2. interpolate points to get points at 10m separation
#3. Calculate energy on segments
target_crs = CRS.from_wkt(target_sr.exportToString())
source_crs = CRS.from_string('EPSG:4326')

results = []
num_batches = len(list(pq_path.glob('batch=*')))
with Progress(TextColumn('Deadheads'),
              BarColumn(),
              MofNCompleteColumn(),
              TimeElapsedColumn()
) as progress:
    outer_task = progress.add_task('Processing batches', total=num_batches)

    with rasterio.open(raster_img) as src:
        for batch in range(num_batches):
            df = pq.read_table(
                pq_path,
                filters=[('batch', '=', batch)],
            ).to_pandas()

            segment_groups = df.groupby('route_id')
            inner_task = progress.add_task('Processing routes',
                                           total=len(segment_groups))
            for route_id, segments in segment_groups:
                lons = segments['lon'].to_numpy()
                lats = segments['lat'].to_numpy()
                dist_traveled = segments['shape_dist_traveled'].to_numpy()
                segment_speed = segments['speed'].to_numpy()

                proj_lons, proj_lats = transform(source_crs, 
                                                 target_crs, 
                                                 lons, lats)
                
                proj_lons = np.asarray(proj_lons)
                proj_lats = np.asarray(proj_lats)

                elevation = np.array(list(src.sample(zip(proj_lons,
                                                         proj_lats)))).flatten()

                if dist_traveled[-1] > 10.0:
                    pts_xyz, cum_dist = interpolate_3d_line(proj_lons, 
                                                            proj_lats,
                                                            dist_traveled, 
                                                            elevation, 
                                                            spacing=10.0)
                    segment_lengths, slopes = compute_slopes(pts_xyz, cum_dist)

                    idx = np.searchsorted(dist_traveled, cum_dist, side='left')

                    speed = np.full(cum_dist.shape, np.nan)
                    valid = idx < len(dist_traveled)
                    speed[valid] = segment_speed[idx[valid]]

                    assert np.all(np.isfinite(speed))
                    assert segments['from'].nunique() == 1
                    assert segments['to'].nunique() == 1

                    slope_df = pd.DataFrame({
                        'pt_order': np.arange(len(pts_xyz)),
                        'x': pts_xyz[:, 0],
                        'y': pts_xyz[:, 1],
                        'z': pts_xyz[:, 2],
                        'seg_slope_pct': slopes,
                        'segment_len': segment_lengths,
                        'cum_dist': cum_dist,
                        'speed': speed
                    })

                    energy = calc_trip_energy(slope_df)
                    del slope_df
                else:
                    energy = 0

                results.append({'from': segments['from'].iloc[0],
                                'to': segments['to'].iloc[0],
                                'energy_consumption': energy})

                progress.advance(inner_task)

            progress.remove_task(inner_task)
            progress.advance(outer_task)

results_df = pd.DataFrame(results, columns=['from', 'to',
                                            'energy_consumption'])
out_path = filtered_data_root / 'deadhead_trips_energy.csv'
results_df.to_csv(out_path, index=False)