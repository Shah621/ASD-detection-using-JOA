import pandas as pd
import sys

# Read the data
df = pd.read_csv('data/Data.csv')

print("="*60)
print("DATA.CSV ANALYSIS")
print("="*60)
print(f"\nShape: {df.shape}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n" + "="*60)
print("COLUMN NAMES:")
print("="*60)
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col}")

print("\n" + "="*60)
print("DATA TYPES:")
print("="*60)
print(df.dtypes)

print("\n" + "="*60)
print("MISSING VALUES:")
print("="*60)
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("No missing values")

print("\n" + "="*60)
print("FIRST 10 ROWS:")
print("="*60)
print(df.head(10).to_string())

print("\n" + "="*60)
print("BASIC STATISTICS:")
print("="*60)
print(df.describe().to_string())

print("\n" + "="*60)
print("UNIQUE VALUES PER COLUMN:")
print("="*60)
for col in df.columns:
    n_unique = df[col].nunique()
    print(f"{col:30s}: {n_unique:5d} unique values")
    if n_unique <= 10:
        print(f"  Values: {sorted(df[col].unique())}")
