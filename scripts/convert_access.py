'''
Cannot use Access files on Apple. This converts the accdb into 
parquet for local use
'''

from access_parser import AccessParser
db = AccessParser('FPA_Data/FPA_FOD_20221014.accdb')
print(db.catalog.keys())  # confirm 'Fires' table name

fires_table = db.parse_table('Fires')  # returns dict of columns
import pandas as pd
df = pd.DataFrame(fires_table)
df['LATITUDE'] = pd.to_numeric(df['LATITUDE'], errors='coerce')
df['LONGITUDE'] = pd.to_numeric(df['LONGITUDE'], errors='coerce')
df['FIRE_YEAR'] = pd.to_numeric(df['FIRE_YEAR'], errors='coerce')
print(df[['LATITUDE', 'LONGITUDE', 'FIRE_YEAR']].isna().sum())
print(f"Total rows: {len(df)}")
df.to_parquet('FPA_Data/fires_full.parquet')