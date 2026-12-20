import argparse
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.transform import rowcol

# Daily 800 m (30 arc-second) CONUS grids from the PRISM web service
# (https://prism.oregonstate.edu/documents/PRISM_downloads_web_service.pdf). Terms of use:
# https://prism.oregonstate.edu/terms ("PRISM Group, Oregon State University, https://prism.oregonstate.edu, accessed <date>").
URL = 'https://services.nacse.org/prism/data/get/us/800m/{var}/{day:%Y%m%d}'
VARIABLES = ['ppt', 'tmin', 'tmax', 'tmean', 'tdmean', 'vpdmax', 'vpdmin']
WINDOW = 365
MAX_FILL_DAYS = 5
MAX_MISSING = 0.10


def raster_path(prism_dir, var, day):
    day = pd.Timestamp(day)
    return Path(prism_dir) / f'{day:%Y%m%d}' / f'prism_{var}_us_30s_{day:%Y%m%d}.tif'


def download(start, end, prism_dir, delay=2.0):
    """Download every variable for every day in [start, end]. PRISM blocks a file after two downloads in 24 h,
    so files already on disk are never fetched again."""
    session = requests.Session()
    session.headers['User-Agent'] = 'phenomap-data/1.0'
    for day in pd.date_range(start, end):
        for var in VARIABLES:
            path = raster_path(prism_dir, var, day)
            if path.exists():
                continue
            r = session.get(URL.format(var=var, day=day), timeout=600)
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                path.write_bytes(z.read(path.name))
            time.sleep(delay)


def cells(src, lat, lon):
    """Row and column of the grid cell containing each point, and whether it lies inside the grid."""
    rows, cols = rowcol(src.transform, lon, lat, op=np.floor)
    rows, cols = np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
    return rows, cols, (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)


def on_grid(lat, lon, raster):
    """True where a point falls on a PRISM cell with data (the CONUS land grid)."""
    with rasterio.open(raster) as src:
        rows, cols, inside = cells(src, lat, lon)
        has_data = ~np.ma.getmaskarray(src.read(1, masked=True))
    keep = np.zeros(len(rows), dtype=bool)
    keep[inside] = has_data[rows[inside], cols[inside]]
    return keep


def windows(lat, lon, dates, prism_dir, window=WINDOW):
    """Daily values [N, window, 7]: out[i, k, v] is variable v at the 800 m cell containing point i, k days before
    dates[i] (k = 0 is the observation day, as in the training features). NaN where PRISM has no data."""
    dates = np.asarray(dates, dtype='datetime64[D]')
    order = np.argsort(dates, kind='stable')
    sorted_dates = dates[order]
    with rasterio.open(raster_path(prism_dir, VARIABLES[0], sorted_dates[-1])) as src:
        rows, cols, inside = cells(src, lat, lon)
    out = np.full((len(dates), window, len(VARIABLES)), np.nan, dtype=np.float32)
    for day in np.arange(sorted_dates[0] - (window - 1), sorted_dates[-1] + 1):
        lo, hi = np.searchsorted(sorted_dates, [day, day + window])
        idx = order[lo:hi]
        idx = idx[inside[idx]]
        if len(idx) == 0:
            continue
        k = (dates[idx] - day).astype(int)
        for v, var in enumerate(VARIABLES):
            with rasterio.open(raster_path(prism_dir, var, day)) as src:
                band = src.read(1, masked=True)
            out[idx, k, v] = band[rows[idx], cols[idx]].filled(np.nan)
    return out


def clean(x):
    """Fill gaps of up to 5 days from the more recent day, round to float16 with 2 decimals, and flag rows with
    at most 10% of days missing in every variable (points off PRISM's CONUS land grid fail)."""
    n, window, n_var = x.shape
    per_var = pd.DataFrame(x.transpose(0, 2, 1).reshape(-1, window)).ffill(axis=1, limit=MAX_FILL_DAYS)
    filled = per_var.to_numpy().reshape(n, n_var, window).transpose(0, 2, 1)
    valid = (np.isnan(filled).mean(axis=1) <= MAX_MISSING).all(axis=1)
    return np.round(filled.astype(np.float16), 2), valid


def save_windows(lat, lon, dates, prism_dir, path):
    """Write the [N, 365, 7] float16 windows of every point to a .npy file, one observation year at a time to bound
    memory. Rows with more than 10% of days missing are NaN. Returns the number of such rows."""
    points = pd.DataFrame({'lat': lat, 'lon': lon, 'day': np.asarray(dates, dtype='datetime64[D]')})
    out = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(len(points), WINDOW, len(VARIABLES)))
    n_invalid = 0
    for _, year in points.groupby(points['day'].dt.year):
        unique = year.drop_duplicates()
        inverse = year.groupby(['lat', 'lon', 'day'], sort=False).ngroup().to_numpy()
        x, valid = clean(windows(unique['lat'].to_numpy(), unique['lon'].to_numpy(), unique['day'].to_numpy(), prism_dir))
        x[~valid] = np.nan
        out[year.index.to_numpy()] = x[inverse]
        n_invalid += int((~valid[inverse]).sum())
    out.flush()
    return n_invalid


def main():
    ap = argparse.ArgumentParser(description='Download daily PRISM 800 m grids for a date range.')
    ap.add_argument('--start', required=True, help='first day, e.g. 2012-01-02 (364 days before the first observation)')
    ap.add_argument('--end', required=True, help='last day, e.g. 2025-12-31')
    ap.add_argument('--prism_dir', required=True)
    args = ap.parse_args()
    download(args.start, args.end, args.prism_dir)


if __name__ == '__main__':
    main()
