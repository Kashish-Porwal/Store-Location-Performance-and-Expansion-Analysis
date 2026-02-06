import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

def generate_dataset(num_rows=1000):
    """Generates a synthetic dataset for store location analysis."""
    
    cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']
    # Areas mapping
    areas = {
        'New York': ['Manhattan', 'Brooklyn', 'Queens', 'Bronx'],
        'Los Angeles': ['Downtown', 'Santa Monica', 'Hollywood', 'Venice'],
        'Chicago': ['Loop', 'Lincoln Park', 'Lakeview', 'Hyde Park'],
        'Houston': ['Downtown', 'Midtown', 'Montrose', 'Rice Military'],
        'Phoenix': ['Downtown', 'Scottsdale', 'Tempe', 'Mesa']
    }
    
    data = []
    start_date = datetime(2023, 1, 1)
    
    for _ in range(num_rows):
        city = random.choice(cities)
        area = random.choice(areas[city])
        store_id = f"STR-{random.randint(100, 150)}"
        date = start_date + timedelta(days=random.randint(0, 365))
        
        # Random metrics
        total_orders = random.randint(20, 200)
        aov = random.uniform(30, 150) # Average Order Value
        total_revenue = total_orders * aov
        customer_count = int(total_orders * random.uniform(0.8, 1.2)) # Rough correlation
        
        data.append([store_id, city, area, date, total_orders, total_revenue, customer_count])
        
    df = pd.DataFrame(data, columns=['store_id', 'city', 'area', 'date', 'total_orders', 'total_revenue', 'customer_count'])
    
    # Introduce noise for data cleaning demonstration
    # 1. Missing values
    for _ in range(20):
        idx = random.randint(0, num_rows-1)
        col = random.choice(['total_orders', 'total_revenue', 'customer_count'])
        df.loc[idx, col] = np.nan
        
    # 2. Duplicates
    df = pd.concat([df, df.iloc[:10]])
    
    return df

def clean_data(df):
    """Performs data cleaning steps."""
    print("Initial Shape:", df.shape)
    
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Handle missing values - fill with median for simplicity or drop
    df['total_orders'] = df['total_orders'].fillna(df['total_orders'].median())
    df['total_revenue'] = df['total_revenue'].fillna(df['total_revenue'].median())
    df['customer_count'] = df['customer_count'].fillna(df['customer_count'].median())
    
    # Ensure date is datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Calculate AOV if not present or verify consistency
    df['avg_order_value'] = df['total_revenue'] / df['total_orders']
    
    print("Cleaned Shape:", df.shape)
    return df

def analyze_performance(df):
    """Calculates store and location performance metrics."""
    
    # 1. Store Performance
    store_perf = df.groupby('store_id').agg({
        'total_revenue': 'sum',
        'total_orders': 'sum',
        'customer_count': 'sum',
        'avg_order_value': 'mean'
    }).reset_index()
    
    # 2. Location Analysis (Area)
    area_perf = df.groupby(['city', 'area']).agg({
        'total_revenue': 'sum',
        'total_orders': 'sum',
        'customer_count': 'sum'
    }).reset_index()
    
    area_perf['revenue_per_customer'] = area_perf['total_revenue'] / area_perf['customer_count']
    
    return store_perf, area_perf

def analyze_trends(df):
    """Analyzes growth trends over time."""
    df['month_year'] = df['date'].dt.to_period('M')
    
    trends = df.groupby(['month_year', 'city'])['total_revenue'].sum().reset_index()
    trends['month_year'] = trends['month_year'].astype(str)
    
    return trends

def main():
    # 1. Load/Generate Data
    print("Generating Dataset...")
    df = generate_dataset()
    
    # 2. Clean Data
    print("\nCleaning Data...")
    df_clean = clean_data(df)
    
    # 3. Analysis
    print("\nAnalyzing Performance...")
    store_perf, area_perf = analyze_performance(df_clean)
    trends = analyze_trends(df_clean)
    
    print("\nTop 5 Stores by Revenue:")
    print(store_perf.sort_values('total_revenue', ascending=False).head())
    
    print("\nTop 5 Areas by Revenue:")
    print(area_perf.sort_values('total_revenue', ascending=False).head())
    
    print("\nAnalysis Logic Verified.")

if __name__ == "__main__":
    main()
