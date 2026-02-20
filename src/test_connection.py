from sqlalchemy import create_engine, text

engine = create_engine("postgresql://ImanTh@localhost:5432/stroke_db")

with engine.connect() as connection:
    result = connection.execute(text("SELECT 1;"))
    value = result.scalar()
    print("Connection successful. Returned:", value)