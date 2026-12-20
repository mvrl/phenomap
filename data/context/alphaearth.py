import ee
import numpy as np
import pandas as pd

# AlphaEarth Foundations annual satellite embeddings on Earth Engine
# (https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL, CC-BY 4.0).
# Needs an Earth Engine account: https://developers.google.com/earth-engine/guides/access
COLLECTION = 'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
BANDS = [f'A{i:02d}' for i in range(64)]
FIRST_YEAR, LAST_YEAR = 2017, 2024
CHUNK = 1000


def embeddings(lat, lon, year):
    """[N, 64] embedding of the 30 m pixel at each point for its year (clamped to 2017-2024), zeros where Earth
    Engine has no data, and [N] whether it had data. Call ee.Initialize() first."""
    points = pd.DataFrame({'lat': lat, 'lon': lon, 'year': np.clip(year, FIRST_YEAR, LAST_YEAR)})
    unique = points.drop_duplicates().reset_index(drop=True)
    inverse = points.groupby(['lat', 'lon', 'year'], sort=False).ngroup().to_numpy()
    out = np.full((len(unique), len(BANDS)), np.nan, dtype=np.float32)
    for y, group in unique.groupby('year'):
        image = ee.ImageCollection(COLLECTION).filterDate(f'{y}-01-01', f'{y + 1}-01-01').mosaic()
        for start in range(0, len(group), CHUNK):
            chunk = group.iloc[start:start + CHUNK]
            features = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([p.lon, p.lat]), {'row': i})
                                             for i, p in chunk.iterrows()])
            samples = image.sampleRegions(collection=features, scale=30, geometries=False).getInfo()
            for f in samples['features']:
                out[f['properties']['row']] = [f['properties'][b] for b in BANDS]
    valid = ~np.isnan(out).any(axis=1)
    return np.nan_to_num(out)[inverse], valid[inverse]
