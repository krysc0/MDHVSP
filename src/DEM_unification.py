import arcpy
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import numpy as np
import pandas as pd
from pathlib import Path
import pyarrow.parquet as pq
from pyproj import Transformer, CRS
from rich.progress import (track, Progress, TextColumn, BarColumn, 
                           MofNCompleteColumn, TimeElapsedColumn)
from config import GIS_DATA_DIR, GIS_PROJECTS_DIR


'''1. Create new project for this work called DEM_unification'''
project_name = "DEM_unification"
aprx = arcpy.mp.CreateArcGISProject(project_path=str(GIS_PROJECTS_DIR),
                                    project_name= project_name)

'''2. Initialize Paths'''
data_root = GIS_DATA_DIR
gdb_root = GIS_PROJECTS_DIR / project_name / f'{project_name}.gdb'
gtfs_data_root = GIS_DATA_DIR / 'gtfs'
deadhead_data_root = Path(r'NJT_Data\\filtered_data\\route_segment_speeds')

'''3. Initialize spatial reference for points analysis and for DEM mask
The entire service area falls within this zone 
NY DEM is already in this sr'''
target_sr = arcpy.SpatialReference("NAD 1983 UTM Zone 18N")

'''4. Create new map to do all of this work in'''
map_obj = aprx.createMap('Map1', 'MAP')

'''5. Get NYS DEM layers from online. SR: NAD 1983 UTM Zone 18N'''
map_obj.addDataFromPath(
data_path='https://elevation.its.ny.gov/arcgis/rest/services/Latest_DEM/ImageServer')
NYS_dem_layer = map_obj.listLayers('Latest_DEM')[0]

'''6. Get NYS DEM Index layer from online. SR: WGS 1984 Web Mercator'''
map_obj.addDataFromPath(
data_path='https://elevation.its.ny.gov/arcgis/rest/services/Dem_Indexes/FeatureServer/4')
NYS_dem_index_layer = map_obj.listLayers('USGS Bare Earth DEM (1 Meter)')[0]

'''7. Project NYS DEM Index Layer to target sr'''
nys_tile_layer = str(gdb_root/ 'NYS_DEM_index')
arcpy.management.Project(
    in_dataset=NYS_dem_index_layer, 
    out_dataset=nys_tile_layer,
    out_coor_system = target_sr)

'''8. Get NJ Dem layer from online
SR: NAD 1983 (2011) StatePlane New Jersey FIPS 2900 (US Feet)'''
map_obj.addDataFromPath(
data_path='https://maps.nj.gov/arcgis/rest/services/Elevation/NJ_10ft_DEM/ImageServer')
NJ_dem_layer = map_obj.listLayers(r'Elevation\NJ_10ft_DEM')[0]

'''9. Create temporary in memory layers for DEM for 
Phialdelphia and Northampton counties with NJT routes
SR: NAD 1983 StatePlane Pennsylvania South FIPS 3702 (US Feet)'''
ph_dem_layer = arcpy.management.MakeRasterLayer(
    in_raster= str(data_root/'PA DEM'/ 'PAMAP_DEM_mosaic_Philadelphia_3m.tif'),
    out_rasterlayer='philadelphia_3m_dem'
)

nh_dem_layer = arcpy.management.MakeRasterLayer(
    in_raster= str(data_root/'PA DEM'/ 'PAMAP_DEM_mosaic_Northampton_3m.tif'),
    out_rasterlayer= 'northampton_3m_dem'
)

'''10. Use gtfs file shapes.txt to create a line feature layer for the routes
SR: WGS 1984'''
shapes_file_path = str(gtfs_data_root / 'shapes.txt')
route_features = str(gdb_root / 'routeFeatures')
arcpy.transit.GTFSShapesToFeatures(shapes_file_path,
                                    route_features)

'''11. Project line feature layer to the target spatial reference'''
route_features_pr = str(gdb_root / 'routeFeaturesProjected')
arcpy.management.Project(route_features, 
                         route_features_pr, 
                         target_sr)

'''12. Create buffer polygon around the routes'''
route_buffer = str(gdb_root / 'NJT_route_buffer')
arcpy.analysis.Buffer(
    in_features=route_features_pr,
    out_feature_class=route_buffer,
    buffer_distance_or_field= '50 Meters',
    dissolve_option='ALL'
)

'''13.  Create fishnet grids and project to target sr for NJ, 
Philly and Northampton'''
fishnet_cell_size = 3281 #feet
for label, dem_layer in [('NJ', NJ_dem_layer), ('philly', ph_dem_layer), 
                     ('northampton', nh_dem_layer)]:
    raster_extent = arcpy.Describe(dem_layer).extent
    temp_layer = f'in_memory\\{label}_fishnet_grid'

    arcpy.management.CreateFishnet(
        out_feature_class= temp_layer,
        origin_coord=f'{raster_extent.XMin} {raster_extent.YMin}', 
        y_axis_coord=f'{raster_extent.XMin} {raster_extent.YMax}',   
        cell_width=fishnet_cell_size,
        cell_height=fishnet_cell_size,
        labels='NO_LABELS',
        template=raster_extent,
        geometry_type='POLYGON'
    )
    fishnet_layer = str(gdb_root/ f'{label}_fishnet_grid')
    arcpy.management.Project(temp_layer, 
                             fishnet_layer, target_sr)
    

'''Helper function to figure out what multiplier to use to 
convert the raster's horizontal elevation to metres'''
def convert_vertical_to_metres(source_sr):
    """Assume elevation units match horizontal units and return their conversion ratio."""
    unit_name = source_sr.linearUnitName.casefold()
    if 'meter' in unit_name:
        return 1.0
    if 'foot' in unit_name or 'feet' in unit_name:
        return 0.3048
    raise ValueError(
        f"Horizontal unit is {source_sr.linearUnitName!r};"
         " expected feet or meters."
    )

'''Helper functions to figure out if there are any points on the deadhead routes 
that are not in the current selection. Use multithreading to speed checks.'''
def get_tile_extents(tile_fl):
    """ 
    Return (N, 4) np array of [xmin, xmax, ymin, ymax] for each selected tile.
    """    
    extents = []
    for row in arcpy.da.SearchCursor(tile_fl, ['SHAPE@']):
        ext = row[0].extent
        extents.append([ext.XMin, ext.XMax, ext.YMin, ext.YMax])
    return np.array(extents, dtype=np.float64)

def check_batch(points, tile_extents, transformer)->np.ndarray:
    """
    Worker function:
    1. load a batch of points
    2. check its points against the tiles' extents
    3. return a mask where any coords. are outsiders to the selected tiles

    Parameters
    ----------
    points: np.ndarray
        batch of points
    tile_extends: np.array
        shape: n_tiles x 4 xmin, ymin, xmax, ymax
    """
    proj_lons, proj_lats = transformer.transform(points[:, 0], points[:, 1])

    # Track which points are outsiders — start by assuming all are outsiders
    outsiders = np.ones(len(points), dtype=bool)

    # Check one tile at a time
    for xmin, xmax, ymin, ymax in tile_extents:
        if not outsiders.any():
            break  # every point is inside a tile

        # search if current outsiders = True are in this tile
        in_this_tile = (
            (proj_lons[outsiders] >= xmin) & (proj_lons[outsiders] <= xmax) &
            (proj_lats[outsiders] >= ymin) & (proj_lats[outsiders] <= ymax)
        )
        outsiders[outsiders] = ~in_this_tile  # mark points inside tile as False

    return outsiders

def add_missing_tiles(
    tile_fl, 
    pq_path: Path = Path(
    r'NJT_Data\\filtered_data\\deadhead_route_segments.parquet'),
    max_workers: int = 24
    ):
    """
    Check batched coordinate pickles against currently selected tiles and
    adds any tiles that were missed to the selection.

    Parameters
    ----------
    tile_fl       : str, feature layer with an existing active selection
    """
    selected_count = int(arcpy.management.GetCount(tile_fl)[0])
    if selected_count == 0:
        raise RuntimeError(f"No tiles intersect NJT route buffer.")
    
    print(f"Initially {selected_count} tiles selected")

    tile_extents = get_tile_extents(tile_fl)
    if tile_extents.size == 0:
        raise RuntimeError("No tiles currently selected — aborting.")

    # export a WKT string representation of the spatial reference
    tile_wkt = arcpy.Describe(tile_fl).spatialReference.exportToString()
    # get CRS from the WKT string
    tile_crs = CRS.from_wkt(tile_wkt)
    source_crs = CRS.from_user_input("EPSG:4326")
    transformer = Transformer.from_crs(source_crs, tile_crs, always_xy=True)

    table = pq.read_table(pq_path, columns=['lat', 'lon'])
    points = np.column_stack([
        table['lon'].to_numpy(),
        table['lat'].to_numpy(),
    ])

    #Split the points across the 24 workers
    batches = np.array_split(points, max_workers)

    with Progress(TextColumn('Route batches'), 
                  BarColumn(), 
                  MofNCompleteColumn(), 
                  TimeElapsedColumn()
    ) as progress:
        batch_task = progress.add_task("Checking batches of points", 
                                       total=len(points))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                check_batch, batch, tile_extents, transformer): len(batch)
                for batch in batches
            }

            futures_index = {f: i for i, f in enumerate(futures)}

            results: list[np.ndarray | None] = [None] * len(futures)
            for future in as_completed(futures):
                i = futures_index[future]
                try:
                    results[i] = future.result()
                except Exception as e:
                    progress.console.print(f"Batch failed: — {e}")
                finally:
                    progress.advance(batch_task)

    valid_results = [r for r in results if r is not None]
    mask = np.concatenate(valid_results)
    excluded_pts = points[mask]
    excluded_pts = {tuple(xy) for xy in excluded_pts}

    if not excluded_pts:
        return 

    temp_fc = 'in_memory\\excluded_pts'

    if arcpy.Exists(temp_fc):
        arcpy.management.Delete(temp_fc)

    sr = arcpy.Describe(tile_fl).spatialReference
    arcpy.management.CreateFeatureclass(
        out_path='in_memory',
        out_name='excluded_pts',
        geometry_type='POINT',
        spatial_reference=sr
    )

    # Add the points to the feature class
    with arcpy.da.InsertCursor(temp_fc, ['SHAPE@XY']) as cursor:
        for xy in excluded_pts:
                cursor.insertRow([xy])

    # Add tiles that intersect excluded points to the selection
    arcpy.management.SelectLayerByLocation(
        in_layer=tile_fl,
        overlap_type="INTERSECT",
        select_features=temp_fc,
        selection_type="ADD_TO_SELECTION"
    )

    arcpy.management.Delete(temp_fc)
    new_selected_count = int(arcpy.management.GetCount(tile_fl)[0])
    print(f"Added {new_selected_count - selected_count} new tiles for the excluded points.")

    return

'''Helper function to select raster tiles that intersect the NJT route lines 
buffer and the points along the deadhead routes from OSRM. 
Involves reprojecting the tiles to WGS84 also.

NOTE: Projecting raster to new spatial coordinate system works only on 
2d horizontal unit conversions.'''
def mosaicking_tile_rasters(dem_layer,
                            tile_layer: str, 
                            output_label: str,
                            route_buffer: str):
    """
    Select DEM tiles intersecting a route buffer, extract the DEM for each
    selected tile, and mosaic the results into a single raster.

    Parameters
    ----------
    data_root : Path
        Root folder for the /DataInput folder
    gdb_root : Path
        Path to a file geodatabase for intermediate feature classes and
        the final mosaic output.
    dem_layer : arcpy.mp.Layer
        Name (or path) of the source DEM raster/image service.
    tile_layer : arcpy.mp.Layer
        Name (or path) of the DEM tile index polygon layer.
    output_label : str
        Used for subfolder name to store per-tile raster exports and 
        name of the final mosaicked raster dataset
    route_buffer : str
        Path to the buffered route feature class used to select tiles.

    Returns
    -------
    str
        Path to the final mosaicked raster.
    """
    # Use the route buffer's CRS for the spatial processing outputs - should be WGS84
    target_sr = arcpy.Describe(route_buffer).spatialReference

    # Create a temporary feature layer for selection
    tile_fl = output_label + "tile_index_lyr"
    if not arcpy.Exists(tile_fl):
        arcpy.management.MakeFeatureLayer(tile_layer, tile_fl)

    # Select > Select by location
    arcpy.management.SelectLayerByLocation(in_layer = tile_fl,
                                            overlap_type="INTERSECT",
                                            select_features= route_buffer)

    # Add tiles needed for the deadhead routes
    add_missing_tiles(tile_fl)

    oid_field = arcpy.Describe(tile_fl).OIDFieldName
    dem_desc = arcpy.Describe(dem_layer)
    dem_sr = dem_desc.spatialReference
    
    if dem_sr.name == target_sr.name:
        vertical_scale = 1.0
    
    else:
        print(f"Projecting DEM tiles from {dem_sr.name} to {target_sr.name}")
        vertical_scale = convert_vertical_to_metres(dem_sr)
        print(
            f"Scaling {output_label} DEM elevations by {vertical_scale:.10f} "
            f"({dem_sr.linearUnitName} to {target_sr.linearUnitName})."
        )

    # Extract in the source CRS first, then project and scale only the tile-sized raster.
    # Delete this output folder if the source DEM, tile layer, or target CRS changes.
    # Unit-adjusted filenames avoid reusing segments from earlier runs.
    output_folder = data_root / (output_label + "_dem_tiles")
    os.makedirs(output_folder, exist_ok=True)

    exported_segments = []
    arcpy.CheckOutExtension("Spatial")
    try:
        with arcpy.da.SearchCursor(in_table=tile_fl,
                                   field_names=[oid_field, "SHAPE@"] ) as cursor:
            for oid, shape in track(cursor, total=int(arcpy.management.GetCount(tile_fl)[0]), 
                                    description=f"Processing {output_label} segments..."):
                native_clip = str(output_folder / f"segment_{oid}_native.tif")
                projected_tile = str(output_folder / f"segment_{oid}_xy_projected.tif")
                out_raster = str(output_folder / f"segment_{oid}_final.tif")

                if arcpy.Exists(out_raster):
                    # Skip segment {oid} - already exists
                    exported_segments.append(out_raster)
                    continue

                if not arcpy.Exists(native_clip):
                    # GET DEM raster for selected tile
                    arcpy.sa.ExtractByMask(dem_layer, shape).save(native_clip)

                if not arcpy.Exists(projected_tile):
                    # Project tile DEM to new CRS
                    arcpy.management.ProjectRaster(
                        in_raster=native_clip,
                        out_raster=projected_tile,
                        out_coor_system=target_sr,
                        resampling_type="BILINEAR",
                        cell_size=3,
                    )

                with arcpy.EnvManager(outputCoordinateSystem=target_sr):
                    # Scale vertical elevation if needed
                    result_raster = arcpy.sa.Raster(projected_tile)
                    if vertical_scale != 1.0:
                        result_raster = result_raster * vertical_scale
                    result_raster.save(out_raster)

                exported_segments.append(out_raster)
    finally:
        arcpy.CheckInExtension("Spatial")

    # Sanity check
    bands = set()
    pixel_types = set()
    for r in exported_segments:
        d = arcpy.Describe(str(r))
        bands.add(d.bandCount)
        pixel_types.add(d.pixelType)
    print("Band counts:", bands)
    print("Pixel types:", pixel_types)

    if not exported_segments:
        raise RuntimeError("No DEM tiles were successfully extracted")

    print(f"Mosaicking {len(exported_segments)} segments...")

    final_mosaic_name = output_label + "_dem_mosaic"
    final_path = str(gdb_root / final_mosaic_name)
    arcpy.management.MosaicToNewRaster(
            input_rasters=[str(r) for r in exported_segments],
            output_location=str(gdb_root),
            raster_dataset_name_with_extension=final_mosaic_name,
            coordinate_system_for_the_raster=target_sr,
            number_of_bands=1,
            pixel_type= '32_BIT_FLOAT',
            mosaic_method='BLEND' # if there's overlap
    )
 
    print(f"Mosaic complete: {final_path}")
 
    return final_path

'''14. Select, Project and Mosaic Northampton, PA DEM tiles'''
nh_fishnet_layer = str(gdb_root/ "northampton_fishnet_grid")
output_label = "northampton"
mosaicking_tile_rasters(nh_dem_layer, nh_fishnet_layer, output_label, route_buffer)

'''15. Select, Project and Mosaic Philadelphia DEM tiles'''
ph_fishnet_layer = str(gdb_root/ "philly_fishnet_grid")
output_label = "philly"
mosaicking_tile_rasters(ph_dem_layer, ph_fishnet_layer, output_label, route_buffer)

'''16. Select, Project and Mosaic NYS DEM tiles'''
output_label = "NYS"
mosaicking_tile_rasters(NYS_dem_layer, nys_tile_layer, output_label, route_buffer)

'''17. Select, Project and Mosaic NJ Fishnet Tiles'''
nj_fishnet_layer = str(gdb_root/ "NJ_fishnet_grid")
output_label = "NJ"
mosaicking_tile_rasters(NJ_dem_layer, nj_fishnet_layer, output_label, route_buffer)

'''18. Resample the raster layers to change cell size to 3 metres'''
dem_layer_names = [
    "NYS_dem_mosaic",
    "NJ_dem_mosaic",
    "northampton_dem_mosaic",
    "philly_dem_mosaic",
]

resampled_dem_layers = []
for dem_layer_name in dem_layer_names:
    dem_layer = str(gdb_root / dem_layer_name)
    output_label = dem_layer_name.split("_")[0]
    dem_desc = arcpy.Describe(dem_layer)
    source_sr = dem_desc.spatialReference
    if source_sr.name != target_sr.name:
        raise ValueError(
            f"{dem_layer} is not in the common target CRS."
            "Project its individual tiles before mosaicking"
        )

    print(
        output_label,
        "| Source cell size:", dem_desc.meanCellWidth, dem_desc.meanCellHeight,
        "| Source SR:", source_sr.name,
        "| Source units:", source_sr.linearUnitName
    )

    resampled_dem = str(gdb_root / f"{output_label}_final")
    

    arcpy.management.Resample(
                in_raster=dem_layer,
                out_raster=resampled_dem,
                cell_size="3",
                resampling_type="BILINEAR",
            )
    
    resampled_dem_layers.append(resampled_dem)

'''19. MOSAIC three rasters to a single new raster'''
final_mosaic_name = f"NJT_serviceArea_DEM"
target_desc = arcpy.Describe(resampled_dem_layers[0])

for raster in resampled_dem_layers:
    raster_desc = arcpy.Describe(raster)
    if (raster_desc.spatialReference.name != target_desc.spatialReference.name
            or abs(raster_desc.meanCellWidth - 3) > 0.001
            or abs(raster_desc.meanCellHeight - 3) > 0.001):
        raise ValueError(f"{raster} is not in the common CRS at 3 m resolution.")

final_mosaic_path = str(gdb_root / final_mosaic_name)
if not arcpy.Exists(final_mosaic_path):
    arcpy.management.MosaicToNewRaster(
        input_rasters=resampled_dem_layers,
        output_location=str(gdb_root),
        raster_dataset_name_with_extension=final_mosaic_name,
        coordinate_system_for_the_raster=target_desc.spatialReference,
        pixel_type="32_BIT_FLOAT",
        number_of_bands=1,
        mosaic_method="BLEND",
    )