import pandas as pd
import sqlite3
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def get_preprocessed_data():
    """Returns train/test splits for the model evaluation."""
    conn = sqlite3.connect('inventory.db')
    vendor_df = pd.read_sql_query("select * from vendor_invoice", conn)
    
    vendor_df['freight_per_unit'] = vendor_df['Freight'] / vendor_df['Quantity']
    
    X = vendor_df[['Quantity', 'Dollars']]
    Y = vendor_df['Freight']
    
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    return X_train, X_test, Y_train, Y_test

def run_eda():
    # EDA and Preprocessing execution
    conn = sqlite3.connect('inventory.db')
    tables = pd.read_sql_query("select name from sqlite_master where type = 'table'", conn)
    print(tables)
    
    for table in tables['name']:
        print('\nTable name:', table)
        df = pd.read_sql_query(f"select * from {table} limit 5", conn)
        print(df)
        
    vendor_df = pd.read_sql_query("select * from vendor_invoice", conn)
    print("\nVendor Invoice Data (head):")
    print(vendor_df.head())
    
    print("\nCorrelation Matrix:")
    print(vendor_df[['Quantity','Freight','Dollars']].corr())
    
    # Heatmap
    plt.figure(figsize=(4, 2))
    sns.heatmap(vendor_df[['Quantity','Freight','Dollars']].corr(), annot=True)
    plt.title('Correlation Heatmap')
    plt.show()
    
    # Scatter plot
    plt.scatter(vendor_df['Quantity'], vendor_df['Freight'], color='#f57a55', label='Quantity')
    plt.scatter(vendor_df['Dollars'], vendor_df['Freight'], color='#7f1e5a', label='Dollars')
    plt.legend()
    plt.ylabel('Freight cost')
    plt.xlabel('Quantity or Dollars')
    plt.title('Freight vs Quantity & Dollars')
    plt.show()
    
    vendor_df['freight_per_unit'] = vendor_df['Freight'] / vendor_df['Quantity']
    print("\nData with freight_per_unit:")
    print(vendor_df)
    
    low_quality = vendor_df['Quantity'].quantile(0.25)
    high_quality = vendor_df['Quantity'].quantile(0.75)
    
    print("\nLow Quantity freight_per_unit:")
    print(vendor_df.loc[vendor_df['Quantity'] < low_quality, 'freight_per_unit'])
    
    print("\nHigh Quantity freight_per_unit:")
    print(vendor_df.loc[vendor_df['Quantity'] > high_quality, 'freight_per_unit'])
    
    print("\nMean freight_per_unit (low quantity):", vendor_df.loc[vendor_df['Quantity'] < low_quality, 'freight_per_unit'].mean())
    print("Mean freight_per_unit (high quantity):", vendor_df.loc[vendor_df['Quantity'] > high_quality, 'freight_per_unit'].mean())
    
    print("\nDataset Summary:")
    print(vendor_df.describe().round())

if __name__ == "__main__":
    run_eda()
