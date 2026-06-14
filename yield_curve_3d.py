"""
Sri Lanka Government Bond Yield Curve - 3D Time Dimension Visualization
Shows the evolution of yield curves over time as a 3D surface plot
"""

import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.colors as mcolors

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

# Maturity in years for x-axis positioning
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
            df = df.sort_values('Date', ascending=True)
            yield_data[maturity] = df
        else:
            print(f"Warning: {filename} not found")
    
    return yield_data


def create_yield_surface_data(yield_data: dict, num_dates: int = 30, date_interval_days: int = 7):
    """
    Create surface data for 3D plotting.
    Returns X (maturity), Y (date index), Z (yield) arrays.
    """
    # Get common date range across all maturities
    all_dates = set()
    for df in yield_data.values():
        all_dates.update(df['Date'].tolist())
    all_dates = sorted(all_dates, reverse=True)
    
    # Select dates at regular intervals
    selected_dates = []
    for i in range(0, len(all_dates), date_interval_days):
        if len(selected_dates) < num_dates:
            selected_dates.append(all_dates[i])
    
    selected_dates = sorted(selected_dates, reverse=True)  # Latest first (at front)
    
    # Define maturities to include (matching screenshot style)
    maturities = ['3M', '6M', '1Y', '2Y', '3Y', '4Y', '5Y', '6Y', '7Y', '8Y', '10Y']
    maturity_values = [MATURITY_YEARS[m] for m in maturities]
    
    # Create meshgrid
    X, Y = np.meshgrid(maturity_values, range(len(selected_dates)))
    Z = np.zeros_like(X, dtype=float)
    
    # Fill Z values with yields
    for i, date in enumerate(selected_dates):
        for j, mat in enumerate(maturities):
            if mat in yield_data:
                df = yield_data[mat]
                # Find closest date
                mask = df['Date'] <= date
                if mask.any():
                    closest_row = df[mask].iloc[-1]  # Last row before or on date
                    Z[i, j] = closest_row['Price']
                else:
                    Z[i, j] = np.nan
            else:
                Z[i, j] = np.nan
    
    # Interpolate missing values (especially for 5Y which has limited data)
    # Use scipy interpolation for each row (date) to fill NaN values
    from scipy import interpolate
    
    for i in range(len(selected_dates)):
        row = Z[i, :]
        valid_mask = ~np.isnan(row)
        
        if valid_mask.sum() >= 2:  # Need at least 2 points to interpolate
            valid_x = np.array(maturity_values)[valid_mask]
            valid_y = row[valid_mask]
            
            # Create interpolation function
            f = interpolate.interp1d(valid_x, valid_y, kind='linear', 
                                     bounds_error=False, fill_value='extrapolate')
            
            # Fill missing values
            for j in range(len(maturities)):
                if np.isnan(Z[i, j]):
                    Z[i, j] = f(maturity_values[j])
    
    return X, Y, Z, selected_dates, maturities


def plot_3d_yield_curve(base_path: str):
    """Create 3D yield curve surface visualization."""
    
    # Load all data
    yield_data = load_yield_data(base_path)
    
    if not yield_data:
        print("No yield data found!")
        return
    
    # Create surface data - use last 20 weeks with weekly intervals
    X, Y, Z, dates, maturities = create_yield_surface_data(
        yield_data, 
        num_dates=20,  # Number of time points to show
        date_interval_days=7  # Weekly intervals
    )
    
    # Create figure with 3D projection
    fig = plt.figure(figsize=(14, 10), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    
    # Create custom colormap (light blue to dark blue gradient like in screenshot)
    colors = ['#C6D9F1', '#8EB4E3', '#5B95D0', '#3570B0', '#1E4D8C', '#0F2952']
    n_bins = 6
    cmap = mcolors.LinearSegmentedColormap.from_list('yield_cmap', colors, N=256)
    
    # Normalize Z values for coloring
    z_min, z_max = np.nanmin(Z), np.nanmax(Z)
    
    # Plot surface with wire frame style matching screenshot
    surf = ax.plot_surface(
        X, Y, Z,
        cmap=cmap,
        edgecolor='#4A72A0',
        linewidth=0.3,
        alpha=0.9,
        antialiased=True,
        shade=True
    )
    
    # Also add wireframe for better definition
    ax.plot_wireframe(
        X, Y, Z,
        color='#4A72A0',
        linewidth=0.2,
        alpha=0.5
    )
    
    # Set axis labels
    ax.set_xlabel('Maturity of Securities (type of security)', fontsize=11, labelpad=10)
    ax.set_ylabel('Date (Time)', fontsize=11, labelpad=10, rotation=0)
    ax.set_zlabel('Yield of Securities', fontsize=11, labelpad=10)
    
    # Set title
    ax.set_title('Yield curve in time dimension', fontsize=16, fontweight='bold', pad=20)
    
    # Configure x-axis (maturity)
    maturity_values = [MATURITY_YEARS[m] for m in maturities]
    ax.set_xticks(maturity_values)
    ax.set_xticklabels([str(v) if v >= 1 else f'{v:.2f}' for v in maturity_values], fontsize=9)
    
    # Configure y-axis (dates) - show only a few date labels
    num_dates_to_show = min(5, len(dates))
    date_indices = np.linspace(0, len(dates)-1, num_dates_to_show, dtype=int)
    ax.set_yticks(date_indices)
    ax.set_yticklabels([dates[i].strftime('%d-%b-%y') for i in date_indices], fontsize=9)
    
    # Configure z-axis (yield)
    z_ticks = np.arange(np.floor(z_min), np.ceil(z_max) + 0.5, 0.5)
    ax.set_zticks(z_ticks)
    ax.set_zticklabels([f'{z:.2f}' for z in z_ticks], fontsize=9)
    
    # Set viewing angle to match screenshot
    ax.view_init(elev=25, azim=240)  # Adjusted angle so latest date is at front
    
    # Adjust pane colors for better visibility
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Add color bar legend with yield ranges
    # Create discrete legend like in screenshot
    yield_ranges = [
        (z_min, z_min + (z_max-z_min)/6),
        (z_min + (z_max-z_min)/6, z_min + 2*(z_max-z_min)/6),
        (z_min + 2*(z_max-z_min)/6, z_min + 3*(z_max-z_min)/6),
        (z_min + 3*(z_max-z_min)/6, z_min + 4*(z_max-z_min)/6),
        (z_min + 4*(z_max-z_min)/6, z_min + 5*(z_max-z_min)/6),
        (z_min + 5*(z_max-z_min)/6, z_max),
    ]
    
    # Create legend patches
    from matplotlib.patches import Patch
    legend_elements = []
    for i, (low, high) in enumerate(yield_ranges):
        color = colors[i]
        label = f'{low:.2f}-{high:.2f}'
        legend_elements.append(Patch(facecolor=color, edgecolor='gray', label=label))
    
    # Add legend below the plot
    fig.legend(handles=legend_elements, 
               loc='lower center', 
               ncol=6, 
               fontsize=9,
               frameon=False,
               bbox_to_anchor=(0.5, 0.02))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    
    # Save the plot
    output_path = Path(base_path) / 'yield_curve_3d.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"\n3D Yield curve saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("3D YIELD CURVE VISUALIZATION SUMMARY")
    print("="*60)
    print(f"Date range: {dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}")
    print(f"Number of time points: {len(dates)}")
    print(f"Maturities included: {', '.join(maturities)}")
    print(f"Yield range: {z_min:.2f}% to {z_max:.2f}%")
    
    # Don't call plt.show() to avoid blocking
    plt.close()


if __name__ == "__main__":
    base_path = "/Users/eminduperera/dev/yield curve project"
    plot_3d_yield_curve(base_path)
