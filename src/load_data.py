import pandas as pd
from sqlalchemy import create_engine

# Database connection
engine = create_engine("postgresql://ImanTh@localhost:5432/stroke_db")

# Load CSV
df = pd.read_csv("data/stroke_data.csv")

# Push to PostgreSQL
df.to_sql(
    name="stroke_data",
    con=engine,
    if_exists="append",   # do not replace table
    index=False
)

print("Data loaded successfully.")