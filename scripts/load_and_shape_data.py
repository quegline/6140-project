import rioxarray
import xarray as xr
import requests
import os

GRIDMET_BASE_URL = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_met_{}_1979_CurrentYear_CONUS.nc"

def grid_met_load(variables : list, start_dt : str, end_dt : str) -> xr.Dataset:
    '''
    Pulls daily weather data from gridMET

    Args: 
        variables (list): variables to pull eg ["tmmx", "tmmn", "rmin", "vs", "erc", "bi"]
        start_dt (str): date of format "YYYY-MM-DD"
        end_dt (str): date of format "YYYY-MM-DD"
    return:
        (xr.Dataset): filtered xarray dataset
    '''
    datasets = {}
    for var in variables:
        ds = xr.open_dataset(GRIDMET_BASE_URL.format(var))
        data_var_name = [v for v in ds.data_vars if v != "crs"][0]
        ds = ds.rename({data_var_name: var})
        ds = ds.sel(day=slice(start_dt, end_dt))
        
        datasets[var] = ds
        print(f"{var}: loaded, shape {ds[var].shape}")
        print(list(datasets["tmmx"].coords))

    gridmet = xr.merge(datasets.values())
    gridmet = gridmet.drop_vars("crs", errors="ignore")

    return gridmet
