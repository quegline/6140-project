import rioxarray
import xarray as xr
import requests
import os
import ee
import numpy as np
from pyproj import Transformer


GRIDMET_BASE_URL = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_{}_1979_CurrentYear_CONUS.nc"
ALBERS_CRS = 'EPSG:5070'  # CONUS Albers Equal Area - true meters, standard for NLCD/USFS products


def grid_met_load(variables : list, start_year : int, end_year : int, bbox : list) -> xr.Dataset:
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
        print(list(datasets["tmmx"].coords))

    gridmet = xr.merge(datasets.values())
    gridmet = gridmet.drop_vars("crs", errors="ignore")

    return gridmet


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


def canopy_load(start_year : int, end_year : int, bbox : list, scale : int) -> xr.Dataset:
    '''
    loads NLCD canopy cover dataset from Google EarthEngine

    args:
        start_year (int): start year
        end_year (int): end year
        bbox (list): of form [xmin, ymin, xmax, ymax] in decimal degrees (EPSG:4326)
        scale: true meters per pixel edge (uses EPSG:5070 Albers, so this is exact - no lat-dependent distortion)
    return:
        ds (xr.Dataset): canopy cover with 'NLCD_Percent_Tree_Canopy_Cover'
    '''
    initialize_ee()

    dataset = ee.ImageCollection('projects/gtac-data-publish/assets/TCC/Product_Version/2025-6')
    print('usfs canopy: projects/gtac-data-publish/assets/TCC/Product_Version/2025-6')
    print('             downloaded')
    tcc = (dataset
           .filter(ee.Filter.calendarRange(start_year, end_year, 'year'))
           .filter(ee.Filter.eq('study_area', 'CONUS'))
           .mosaic())
    print(f'             filtered CONUS {start_year, end_year}')

    aoi = ee.Geometry.Rectangle(bbox)
    clipped = tcc.select('NLCD_Percent_Tree_Canopy_Cover').clip(aoi)
    ic = ee.ImageCollection([clipped])
    print('clipped')

    transformer = Transformer.from_crs('EPSG:4326', ALBERS_CRS, always_xy=True)

    corners_lonlat = [
        (bbox[0], bbox[1]),  # xmin, ymin
        (bbox[2], bbox[1]),  # xmax, ymin
        (bbox[0], bbox[3]),  # xmin, ymax
        (bbox[2], bbox[3]),  # xmax, ymax
    ]
    corners_m = [transformer.transform(lon, lat) for lon, lat in corners_lonlat]

    xs_m = [c[0] for c in corners_m]
    ys_m = [c[1] for c in corners_m]
    xmin_m, xmax_m = min(xs_m), max(xs_m)
    ymin_m, ymax_m = min(ys_m), max(ys_m)

    crs_transform = (scale, 0, xmin_m, 0, -scale, ymax_m)

    width_px = int((xmax_m - xmin_m) / scale)
    height_px = int((ymax_m - ymin_m) / scale)
    shape_2d = (height_px, width_px)
    # create xarray dataset
    ds = xr.open_dataset(
        ic,
        engine='ee',
        crs=ALBERS_CRS,
        crs_transform=crs_transform,
        shape_2d=shape_2d,
    )

    # assign day to time
    ds = ds.assign_coords(time=[np.datetime64(f'{start_year}-01-01')])
    return ds