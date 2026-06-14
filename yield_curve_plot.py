"""
Sri Lanka Government Bond Yield Curve Visualization
Matches the style from investing.com yield curve chart
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import numpy as np
from pathlib import Path

# Define maturity files and their corresponding labels
MATURITY_FILES = {
    '3M': 'Sri Lanka 3-Month Bond Yield Historical Data.csv',
    '6M': 'Sri Lanka 6-Month Bond Yield Historical Data.csv',
    '1Y': 'Sri Lanka 1-Year Bond Yield Historical Data.csv',
    '2Y': 'Sri Lanka 2-Year Bond Yield Historical Data.csv',
    '3Y': 'Sri Lanka 3-Year Bond Yield Historical Data.csv',
    '4Y': 'Sri Lanka 4-Year Bond Yield Historical Data.csv',
    '5Y': 'Sri Lanka 5-Year Bond Yield Historical Data.csv',
    '6Y': 'Sri Lanka 6-Year Bond Yield Historical Data.csv',
    '7Y': 'Sri Lanka 7-Year Bond Yield Historical Data.csv',
    '8Y': 'Sri Lanka 8-Year Bond Yield Historical Data.csv',
    '9Y': 'Sri Lanka 9-Year Bond Yield Historical Data.csv',
    '10Y': 'Sri Lanka 10-Year Bond Yield Historical Data.csv',
    '15Y': 'Sri Lanka 15-Year Bond Yield Historical Data.csv',
}

# Maturity in years for x-axis positioning (numeric values)
MATURITY_YEARS = {
    '3M': 0.25,
    '6M': 0.5,
    '1Y': 1,
    '2Y': 2,
    '3Y': 3,
    '4Y': 4,
    '5Y': 5,
    '6Y': 6,
    '7Y': 7,
    '8Y': 8,
    '9Y': 9,
    '10Y': 10,
    '15Y': 15,
}

def load_yield_data(base_path: str) -> dict:
    """Load all yield data from CSV files."""
    yield_data = {}
    
    for maturity, filename in MATURITY_FILES.items():
        filepath = Path(base_path) / filename
        if filepath.exists():
            df = pd.read_csv(filepath)
            df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
            df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
            df = df.sort_values('Date', ascending=False)
            yield_data[maturity] = df
        else:
            print(f"Warning: {filename} not found")
    
    return yield_data


def get_yield_for_date(yield_data: dict, target_date: datetime) -> dict:
    """Get yield values for each maturity closest to target date."""
    yields = {}
    
    for maturity, df in yield_data.items():
        # Find closest date on or before target date
        mask = df['Date'] <= target_date
        if mask.any():
            closest_row = df[mask].iloc[0]
            yields[maturity] = closest_row['Price']
        else:
            # If no data before target date, get the oldest available
            yields[maturity] = df.iloc[-1]['Price']
    
    return yields


def plot_yield_curve(base_path: str):
    """Create yield curve visualization similar to investing.com style."""
    
    # Load all data
    yield_data = load_yield_data(base_path)
    
    if not yield_data:
        print("No yield data found!")
        return
    
    # Get the most recent date from any file
    all_dates = []
    for df in yield_data.values():
        all_dates.extend(df['Date'].tolist())
    latest_date = max(all_dates)
    
    # Calculate dates for historical comparison
    one_month_ago = latest_date - timedelta(days=30)
    one_year_ago = latest_date - timedelta(days=365)
    
    # Get yields for each time period
    current_yields = get_yield_for_date(yield_data, latest_date)
    month_ago_yields = get_yield_for_date(yield_data, one_month_ago)
    year_ago_yields = get_yield_for_date(yield_data, one_year_ago)
    
    # Prepare data for plotting - use only maturities shown in screenshot
    # Focus on: 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 15Y (matching the screenshot)
    display_maturities = ['6M', '1Y', '2Y', '3Y', '5Y', '7Y', '10Y', '15Y']
    
    x_positions = []
    x_labels = []
    current_y = []
    month_ago_y = []
    year_ago_y = []
    
    for mat in display_maturities:
        if mat in current_yields:
            x_positions.append(MATURITY_YEARS[mat])
            x_labels.append(mat)
            current_y.append(current_yields[mat])
            month_ago_y.append(month_ago_yields.get(mat, np.nan))
            year_ago_y.append(year_ago_yields.get(mat, np.nan))
    
    # Create the plot with investing.com style
    fig, ax = plt.subplots(figsize=(12, 7), facecolor='white')
    ax.set_facecolor('white')
    
    # Plot filled area under current curve (light blue fill like in screenshot)
    ax.fill_between(x_positions, current_y, alpha=0.3, color='#4A90D9', label='_nolegend_')
    
    # Plot current yield curve (dark blue line)
    ax.plot(x_positions, current_y, 'o-', color='#1E5AA8', linewidth=2.5, 
            markersize=6, label='Current', markerfacecolor='#1E5AA8')
    
    # Plot 1 month ago (gray line - thinner)
    if not all(np.isnan(v) for v in month_ago_y):
        ax.plot(x_positions, month_ago_y, 's--', color='#666666', linewidth=1.5, 
                markersize=4, label='1 Month Ago', alpha=0.7)
    
    # Plot 1 year ago (darker gray line - thinner)
    if not all(np.isnan(v) for v in year_ago_y):
        ax.plot(x_positions, year_ago_y, '^--', color='#333333', linewidth=1.5, 
                markersize=4, label='1 Year Ago', alpha=0.7)
    
    # Style the axes
    ax.set_xlabel('', fontsize=11)
    ax.set_ylabel('', fontsize=11)
    
    # Set x-axis ticks to show maturity labels
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=11)
    
    # Format y-axis as percentage
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))
    ax.tick_params(axis='y', labelsize=11)
    
    # Add grid (light gray, only horizontal)
    ax.grid(True, axis='y', linestyle='-', alpha=0.3, color='#CCCCCC')
    ax.grid(True, axis='x', linestyle='-', alpha=0.3, color='#CCCCCC')
    
    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#CCCCCC')
    ax.spines['bottom'].set_color('#CCCCCC')
    
    # Add title
    ax.set_title('Yield Curve', fontsize=16, fontweight='bold', loc='left', pad=20)
    
    # Add legend (positioned like in screenshot - top left, horizontal)
    legend = ax.legend(loc='upper left', frameon=False, ncol=3, fontsize=10,
                       handlelength=2, columnspacing=2)
    
    # Set y-axis limits with some padding
    all_yields = current_y + [y for y in month_ago_y if not np.isnan(y)] + [y for y in year_ago_y if not np.isnan(y)]
    y_min = min(all_yields) - 1
    y_max = max(all_yields) + 1
    ax.set_ylim(y_min, y_max)
    
    # Set x-axis limits
    ax.set_xlim(0, 16)
    
    # Add last update timestamp
    update_text = f"Last Update: {latest_date.strftime('%Y-%m-%d %H:%M:%S')}"
    ax.text(0.5, -0.08, update_text, transform=ax.transAxes, 
            ha='center', fontsize=10, color='#666666')
    
    # Add investing.com watermark style
    ax.text(0.02, 0.02, 'Investing.com', transform=ax.transAxes,
            fontsize=14, color='#CCCCCC', alpha=0.5, fontweight='bold')
    
    plt.tight_layout()
    
    # Save the plot
    output_path = Path(base_path) / 'yield_curve.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"\nYield curve saved to: {output_path}")
    
    # Also display if running interactively
    plt.show()
    
    # Print yield data summary
    print("\n" + "="*60)
    print("SRI LANKA GOVERNMENT BOND YIELD CURVE DATA")
    print("="*60)
    print(f"\nCurrent Yields (as of {latest_date.strftime('%Y-%m-%d')}):")
    print("-" * 40)
    for mat in display_maturities:
        if mat in current_yields:
            print(f"  {mat:>4}: {current_yields[mat]:>6.3f}%")
    
    print(f"\n1 Month Ago (as of {one_month_ago.strftime('%Y-%m-%d')}):")
    print("-" * 40)
    for mat in display_maturities:
        if mat in month_ago_yields and not np.isnan(month_ago_yields[mat]):
            print(f"  {mat:>4}: {month_ago_yields[mat]:>6.3f}%")
    
    print(f"\n1 Year Ago (as of {one_year_ago.strftime('%Y-%m-%d')}):")
    print("-" * 40)
    for mat in display_maturities:
        if mat in year_ago_yields and not np.isnan(year_ago_yields[mat]):
            print(f"  {mat:>4}: {year_ago_yields[mat]:>6.3f}%")


if __name__ == "__main__":
    # Use the current directory where CSV files are located
    base_path = "/Users/eminduperera/dev/yield curve project"
    plot_yield_curve(base_path)
