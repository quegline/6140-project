import xarray as xr
import ee
import numpy as np
from pyproj import Transformer
import math
import pyodbc
import pandas as pd
from decimal import Decimal
import sqlite3


GRIDMET_BASE_URL = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_{}_1979_CurrentYear_CONUS.nc"
ALBERS_CRS = 'EPSG:5070'  # CONUS Albers Equal Area


def get_densified_albers_bounds(bbox, crs_from='EPSG:4326', crs_to=ALBERS_CRS, n_points=50):
    '''
    Reprojects many points along the bbox perimeter (not just corners) to get a
    true enclosing bounding box in the target CRS, accounting for projection curvature.
    Using only 4 corners can miss bulging edges under conic projections like Albers.
    '''
    transformer = Transformer.from_crs(crs_from, crs_to, always_xy=True)
    xmin, ymin, xmax, ymax = bbox

    lons = np.linspace(xmin, xmax, n_points)
    lats = np.linspace(ymin, ymax, n_points)

    perimeter_points = (
        [(lon, ymax) for lon in lons] +
        [(lon, ymin) for lon in lons] +
        [(xmin, lat) for lat in lats] +
        [(xmax, lat) for lat in lats]
    )

    transformed = [transformer.transform(lon, lat) for lon, lat in perimeter_points]
    xs = [p[0] for p in transformed]
    ys = [p[1] for p in transformed]

    return min(xs), max(xs), min(ys), max(ys)


def grid_met_load(variables: list, start_year: int, end_year: int, bbox: list) -> xr.Dataset:
    '''
    Pulls daily weather data from gridMET

    Args:
        variables (list): variables to pull eg ["tmmx", "tmmn", "rmin", "vs", "erc", "bi"]
        start_year (int): start year
        end_year (int): end year
        bbox (list): [xmin, ymin, xmax, ymax] in decimal degrees
    return:
        (xr.Dataset): filtered xarray dataset
    '''
    xmin, ymin, xmax, ymax = bbox

    datasets = {}
    for var in variables:
        ds = xr.open_dataset(GRIDMET_BASE_URL.format(var))
        data_var_name = [v for v in ds.data_vars if v != "crs"][0]
        ds = ds.rename({data_var_name: var})
        ds = ds.sel(day=slice(f"{start_year}-01-01", f"{end_year}-12-31"))
        ds = ds.sel(lon=slice(xmin, xmax), lat=slice(ymax, ymin))
        datasets[var] = ds
        print(f"{var}: loaded, shape {ds[var].shape}")

    gridmet = xr.merge(datasets.values())
    gridmet = gridmet.drop_vars("crs", errors="ignore")

    return gridmet

def add_days_since_last_prec(ds : xr.Dataset, threshold=1.0):
    '''
    Adds a 'days_since_precip' feature to the dataset: for each day/lat/lon,
    the number of days since precipitation last exceeded pr_threshold (mm).
    
    Args:
        ds (xr.Dataset): dataset containing 'pr' variable with 'day' dimension
        threshold (float): minimum precip (mm) to count as a "rain day"
    
    Returns:
        xr.Dataset: original dataset with new 'days_since_precip' variable added
    '''

    precip_over_thresh = ds['pr'] > threshold

    day_x = xr.DataArray(
        np.arange(ds.dims['day']),
        dims='day',
        coords={'day' : ds['day']}
    )

    rain_x = day_x.where(precip_over_thresh)
    last_rain_x = rain_x.ffill(dim='day')
    days_since = day_x - last_rain_x
    days_since = days_since.fillna(day_x)
    ds = ds.assign(add_days_since_last_prec=days_since)
    return ds


def initialize_ee(project='cs6140-ml-wildfire-project'):
    '''
    initialize with Google Earth Engine
    might need an account, I was able to use my gmail
    '''
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def canopy_load(start_year: int, end_year: int, bbox: list, scale: int) -> xr.Dataset:
    '''
    loads NLCD canopy cover dataset from Google Earth Engine

    args:
        start_year (int): start year
        end_year (int): end year
        bbox (list): of form [xmin, ymin, xmax, ymax] in decimal degrees (EPSG:4326)
        scale: true meters per pixel edge (EPSG:5070 Albers)
    return:
        ds (xr.Dataset): canopy cover with 'NLCD_Percent_Tree_Canopy_Cover'
    '''
    initialize_ee()

    dataset = ee.ImageCollection('projects/gtac-data-publish/assets/TCC/Product_Version/2025-6')
    tcc = (dataset
           .filter(ee.Filter.calendarRange(start_year, end_year, 'year'))
           .filter(ee.Filter.eq('study_area', 'CONUS'))
           .mosaic())

    xmin_m, xmax_m, ymin_m, ymax_m = get_densified_albers_bounds(bbox)

    # Buffer by one pixel on each side so EE has real neighborhood data for edge
    # resampling, then trim back to the true extent below - avoids empty edge pixels.
    buffer = scale
    aoi_albers_buffered = ee.Geometry.Rectangle(
        [xmin_m - buffer, ymin_m - buffer, xmax_m + buffer, ymax_m + buffer],
        proj=ALBERS_CRS,
        geodesic=False
    )
    clipped = tcc.select('NLCD_Percent_Tree_Canopy_Cover').clip(aoi_albers_buffered)
    ic = ee.ImageCollection([clipped])

    crs_transform = (scale, 0, xmin_m - buffer, 0, -scale, ymax_m + buffer)
    width_px = math.floor((xmax_m - xmin_m) / scale) + 2
    height_px = math.floor((ymax_m - ymin_m) / scale) + 2
    shape_2d = (width_px, height_px)

    ds = xr.open_dataset(
        ic,
        engine='ee',
        crs=ALBERS_CRS,
        crs_transform=crs_transform,
        shape_2d=shape_2d,
    )
    ds = ds.isel(x=slice(1, -1), y=slice(1, -1))
    ds = ds.assign_coords(time=[np.datetime64(f'{start_year}-01-01')])
    return ds


def landcover_load(start_year: int, end_year: int, bbox: list, scale: int) -> xr.Dataset:
    '''
    loads Annual NLCD land cover classification dataset from Google Earth Engine

    args:
        start_year (int): start year
        end_year (int): end year
        bbox (list): of form [xmin, ymin, xmax, ymax] in decimal degrees
        scale: true meters per pixel edge (EPSG:5070 Albers)
    return:
        ds (xr.Dataset): land cover with 'b1' band (raw NLCD class codes)
    '''
    initialize_ee()

    dataset = ee.ImageCollection('projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER')
    nlcd = dataset.filter(ee.Filter.stringContains('system:index', str(start_year))).first()

    xmin_m, xmax_m, ymin_m, ymax_m = get_densified_albers_bounds(bbox)

    buffer = scale
    aoi_albers_buffered = ee.Geometry.Rectangle(
        [xmin_m - buffer, ymin_m - buffer, xmax_m + buffer, ymax_m + buffer],
        proj=ALBERS_CRS,
        geodesic=False
    )
    clipped = nlcd.select('b1').clip(aoi_albers_buffered)
    ic = ee.ImageCollection([clipped])

    crs_transform = (scale, 0, xmin_m - buffer, 0, -scale, ymax_m + buffer)
    width_px = math.floor((xmax_m - xmin_m) / scale) + 2
    height_px = math.floor((ymax_m - ymin_m) / scale) + 2
    shape_2d = (width_px, height_px)

    ds = xr.open_dataset(
        ic,
        engine='ee',
        crs=ALBERS_CRS,
        crs_transform=crs_transform,
        shape_2d=shape_2d,
    )
    ds = ds.isel(x=slice(1, -1), y=slice(1, -1))
    ds = ds.assign_coords(time=[np.datetime64(f'{start_year}-01-01')])
    return ds

def fireoccurences_load(start_year: int, end_year: int, bbox: list, scale: int) -> xr.Dataset:
    '''
    Pulls fire occurences within the defined time/space range from the 2022 USFS dataset

    Tries to query the source Access database directly via pyodbc (requires the
    Microsoft Access ODBC driver, available on Windows). If that driver is not
    available (e.g. on macOS/Linux, where no Microsoft Access driver exists),
    falls back to querying a local pre-exported parquet copy of the same table
    (./FPA_Data/fires_full.parquet) instead

    Args:
        start_year (int): start year
        end_year (int): end year
        bbox (list): [xmin, ymin, xmax, ymax] in decimal degrees
    return:
        (xr.Dataset): filtered xarray dataset
    '''
    xmin, ymin, xmax, ymax = bbox

    sql = f'select STATE,COUNTY,FIPS_CODE,LATITUDE,LONGITUDE,FIRE_YEAR,DISCOVERY_DOY,FIRE_SIZE,FIRE_SIZE_CLASS from Fires  \
    where ((LATITUDE>={ymin}) and (LATITUDE<={ymax})) \
        and ((LONGITUDE>={xmin}) and (LONGITUDE<={xmax})) \
            and ((FIRE_YEAR>={start_year}) and (FIRE_YEAR<={end_year}));'

    try:
        import pyodbc
        conn = pyodbc.connect(r'Driver={Microsoft Access Driver (*.mdb, *.accdb)};DBQ=.\FPA_Data\FPA_FOD_20221014.accdb;')
        cursor = conn.cursor()
        rows = cursor.execute(sql).fetchall()
        column_list = [column[0] for column in cursor.description]
        conn.close()

        # convert pyodbc rows to dataframe, converting Decimal to float
        rowlist = []
        for row in rows:
            rowtuple = tuple(row)
            ftuple = tuple(float(x) if isinstance(x, Decimal) else x for x in rowtuple)
            rowlist.append(ftuple)
        df = pd.DataFrame(rowlist, columns=column_list)

    except Exception as e:
        print(f"Access driver unavailable ({e}), falling back to local parquet file")
        full_df = pd.read_parquet('./FPA_Data/fires_full.parquet')
        df = full_df[
            (full_df['LATITUDE'] >= ymin) & (full_df['LATITUDE'] <= ymax) &
            (full_df['LONGITUDE'] >= xmin) & (full_df['LONGITUDE'] <= xmax) &
            (full_df['FIRE_YEAR'] >= start_year) & (full_df['FIRE_YEAR'] <= end_year)
        ][['STATE', 'COUNTY', 'FIPS_CODE', 'LATITUDE', 'LONGITUDE', 'FIRE_YEAR', 'DISCOVERY_DOY','FIRE_SIZE']].copy()
        # match dtype handling of the pyodbc branch
        for col in df.columns:
            df[col] = df[col].apply(lambda x: float(x) if isinstance(x, Decimal) else x)

    gridmet = xr.Dataset.from_dataframe(df)

    return gridmet

def check_grid_alignment(ds_a, ds_b, name_a='A', name_b='B',
                          x_dim_a='x', y_dim_a='y', crs_a='EPSG:4326',
                          x_dim_b='lon', y_dim_b='lat', crs_b='EPSG:4326'):
    '''
    Non-visual sanity check for whether two spatial datasets will align cleanly.
    Reprojects both datasets' bounds to EPSG:4326 (lon/lat) for a fair comparison,
    regardless of what CRS each dataset's coordinates are natively stored in.
    AI-Created function - see claude_use.md
    '''
    def get_lonlat_bounds(ds, x_dim, y_dim, crs):
        x_vals, y_vals = ds[x_dim].values, ds[y_dim].values
        if crs == 'EPSG:4326':
            return x_vals.min(), x_vals.max(), y_vals.min(), y_vals.max(), x_vals, y_vals

        transformer = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
        corners = [
            (x_vals.min(), y_vals.min()),
            (x_vals.max(), y_vals.min()),
            (x_vals.min(), y_vals.max()),
            (x_vals.max(), y_vals.max()),
        ]
        corners_lonlat = [transformer.transform(x, y) for x, y in corners]
        lons = [c[0] for c in corners_lonlat]
        lats = [c[1] for c in corners_lonlat]
        return min(lons), max(lons), min(lats), max(lats), x_vals, y_vals

    xmin_a, xmax_a, ymin_a, ymax_a, x_a, y_a = get_lonlat_bounds(ds_a, x_dim_a, y_dim_a, crs_a)
    xmin_b, xmax_b, ymin_b, ymax_b, x_b, y_b = get_lonlat_bounds(ds_b, x_dim_b, y_dim_b, crs_b)

    print(f"--- {name_a} (reprojected to lon/lat) ---")
    print(f"  x range: {xmin_a:.4f} to {xmax_a:.4f}  (n={len(x_a)})")
    print(f"  y range: {ymin_a:.4f} to {ymax_a:.4f}  (n={len(y_a)})")

    print(f"--- {name_b} (reprojected to lon/lat) ---")
    print(f"  x range: {xmin_b:.4f} to {xmax_b:.4f}  (n={len(x_b)})")
    print(f"  y range: {ymin_b:.4f} to {ymax_b:.4f}  (n={len(y_b)})")

    x_overlap = max(xmin_a, xmin_b) < min(xmax_a, xmax_b)
    y_overlap = max(ymin_a, ymin_b) < min(ymax_a, ymax_b)
    print(f"--- overlap check ---")
    print(f"  x overlaps: {x_overlap}")
    print(f"  y overlaps: {y_overlap}")
    if not (x_overlap and y_overlap):
        print("  WARNING: bounding boxes do not overlap at all — datasets cover different areas.")
    else:
        print("  bounds overlap confirmed")

    res_deg_a_x = (xmax_a - xmin_a) / len(x_a)
    res_deg_a_y = (ymax_a - ymin_a) / len(y_a)
    res_deg_b_x = (xmax_b - xmin_b) / len(x_b)
    res_deg_b_y = (ymax_b - ymin_b) / len(y_b)
    print(f"--- approx resolution (degrees/pixel) ---")
    print(f"  {name_a}: dx={res_deg_a_x:.5f}, dy={res_deg_a_y:.5f}")
    print(f"  {name_b}: dx={res_deg_b_x:.5f}, dy={res_deg_b_y:.5f}")
    print(f"  ratio ({name_a}/{name_b}): x={res_deg_a_x/res_deg_b_x:.2f}, y={res_deg_a_y/res_deg_b_y:.2f}")

    return {'x_overlap': x_overlap, 'y_overlap': y_overlap}
