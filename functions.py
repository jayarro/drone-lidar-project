import numpy as np
import pandas as pd
from rosbags.rosbag1 import Reader
from rosbags.serde import deserialize_cdr, ros1_to_cdr
from rosbags.typesys import get_types_from_msg, register_types
import plotly.graph_objects as go
from typing import Optional
import matplotlib.pyplot as plt
import open3d as o3d
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def basic_eda(df: pd.DataFrame, file_name: str, datetime: str='datetime') -> None:
    """Performs a basic exploratory data analysis on a time-series DataFrame.

     This function calculates and prints key summary statistics for a given
     DataFrame, including the total number of data points, the time duration
     covered, and the average polling rate in Hertz based on unique timestamps.

    Returns: None

    """
    num_points = len(df)

    if not num_points:
        print("Dataframe is empty.")

    else:
        num_cycles = df[datetime].nunique()
        start_time = df[datetime].min()
        end_time = df[datetime].max()
        data_duration = end_time - start_time

        total_seconds = data_duration.total_seconds()
        minutes = int(total_seconds // 60)
        seconds = int(total_seconds % 60)
        polling_rate_hz = num_cycles / total_seconds

        df_summary = f"""
        ---Summary of {file_name} File---
        Total Data Points: {num_points}
        Time Period Covered: {minutes} minutes, {seconds} seconds

        Average Polling Rate(hz): {polling_rate_hz: .1f} Hz
        """

        print(df_summary)


def multi_pyplot(df: pd.DataFrame, 
                 x: str, 
                 y1: str, 
                 title: str, 
                 y2: Optional[str] = None,
                 y3: Optional[str] = None,
                 units: str = "meters") -> go.Figure:
    """
    Create a line plot with up to three traces.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing the data
    x : str
        Column name for x-axis
    y1 : str
        Column name for first y trace (required)
    title : str
        Plot title
    y2 : Optional[str]
        Column name for second y trace (optional)
    y3 : Optional[str]
        Column name for third y trace (optional)
    units : str
        Units for y-axis label (default: "meters")
    
    Returns:
    --------
    go.Figure : Plotly figure object
    """
    
    fig = go.Figure()
    
    # define color palette for up to 3 traces
    colors = {
        'trace1': 'darkgreen',
        'trace2': 'deepskyblue', 
        'trace3': 'crimson'
    }
    
    # clean up column names for display
    x_name = x.replace('_', ' ').title()
    
    # list to collect all y-axis names for the combined label
    y_names = []
    
    # add first trace (always present)
    y1_name = y1.replace('_', ' ').title()
    y_names.append(y1_name)
    fig.add_trace(go.Scatter(
        x=df[x],
        y=df[y1],
        name=y1_name,
        mode='lines',
        line=dict(color=colors['trace1'], width=2, dash='solid')
    ))
    
    # add second trace if provided
    if y2:
        y2_name = y2.replace('_', ' ').title()
        y_names.append(y2_name)
        fig.add_trace(go.Scatter(
            x=df[x],
            y=df[y2],
            name=y2_name,
            mode='lines',
            line=dict(color=colors['trace2'], width=2, dash='solid')
        ))
    
    # add third trace if provided
    if y3:
        y3_name = y3.replace('_', ' ').title()
        y_names.append(y3_name)
        fig.add_trace(go.Scatter(
            x=df[x],
            y=df[y3],
            name=y3_name,
            mode='lines',
            line=dict(color=colors['trace3'], width=2, dash='solid')
        ))
    
    # create combined y-axis title
    if len(y_names) == 1:
        yaxis_title = f"{y_names[0]} ({units})"
    else:
        yaxis_title = f"{' / '.join(y_names)} ({units})"
    
    # update layout
    fig.update_layout(
        title_text=title,
        xaxis_title=x_name,
        yaxis_title=yaxis_title,
        hovermode='x unified',  # Shows all values at once when hovering
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig



def plot_large_timeseries(df, datetime_col, value_col,
                           title="Height over Time"):
    """
    Plot a time series with datetime on x-axis and values on y-axis.
   
   
    Returns: 
        fig : matplotlib.figure.Figure
            The figure object
        ax : matplotlib.axes.Axes
            The axes object
    """

    figsize=(12,6)

    # ensure datetime column is datetime type
    if not pd.api.types.is_datetime64_any_dtype(df[datetime_col]):
        df[datetime_col] = pd.to_datetime(df[datetime_col])

    # ensure data frame is sorted correctly 
    df_sorted = df.sort_values(datetime_col).copy()
  
    fig, ax = plt.subplots(figsize=figsize)

    # using plot for better performance than scatter
    ax.plot(df[datetime_col], df[value_col], 
            linewidth=0.5, alpha=0.7, color='blue')

    # define labels
    ax.set_title(title)
    ax.set_xlabel('Time')
    ax.set_ylabel('Height (meters)')
    ax.grid(True, alpha=0.3)

    # rotate x-axis labels 
    plt.xticks(rotation=45)
    plt.tight_layout()

    return fig, ax



def remove_outliers_iqr(df: pd.DataFrame, 
                        column: str, 
                        iqr_multiplier: float = 1.5) -> pd.DataFrame:
    """
    Removes rows with outliers from a DataFrame based on the IQR method for a specific column.

    Parameters:
    -----------
    df : pd.DataFrame
        The input DataFrame.
    column : str
        The name of the column to check for outliers.
    iqr_multiplier : float, optional
        The multiplier for the IQR to define the outlier bounds (default is 1.5).

    Returns:
    --------
    pd.DataFrame
        A new DataFrame with the outlier rows removed.
    """
    # make a copy to avoid modifying the original DataFrame
    df_copy = df.copy()
    
    # calculate quartiles and IQR
    q1 = df_copy[column].quantile(0.25)
    q3 = df_copy[column].quantile(0.75)
    iqr = q3 - q1
    
    # define the outlier bounds
    lower_bound = q1 - (iqr_multiplier * iqr)
    upper_bound = q3 + (iqr_multiplier * iqr)
    
    # create a boolean mask to identify inliers (non-outliers)
    inlier_mask = (df_copy[column] >= lower_bound) & (df_copy[column] <= upper_bound)
    
  
    total_rows = len(df_copy)
    outliers_removed = total_rows - inlier_mask.sum()
    
    print(f"Outlier Detection Statistics for '{column}':")
    print(f"  Q1 (25th percentile): {q1:.3f}")
    print(f"  Q3 (75th percentile): {q3:.3f}")
    print(f"  IQR: {iqr:.3f}")
    print(f"  Lower bound: {lower_bound:.3f}")
    print(f"  Upper bound: {upper_bound:.3f}")
    print(f"  Outliers removed: {outliers_removed} ({outliers_removed / total_rows * 100:.2f}%)")
    
    # filter the DataFrame to keep only the inliers
    df_cleaned = df_copy[inlier_mask]
    
    print(f"  Rows remaining: {len(df_cleaned)}")
    
    return df_cleaned



def process_lidar_data(df: pd.DataFrame,
                          z_column: str = 'z',
                          window_size: int = 10) -> pd.DataFrame:
    """
    Downsamples a time-series DataFrame using non-overlapping windows.

    This function reduces the size of a DataFrame by grouping consecutive rows
    into fixed-size, non-overlapping chunks (windows) and aggregating each
    chunk into a single row.

    The aggregation is performed as follows:
    - The specified `z_column` is averaged ('mean').
    - All other columns (e.g., 'datetime') take the 'first' value from the window.

    This method is useful for reducing data volume while preserving the general
    trend over time. It is not a moving average, as the windows do not overlap.

    Parameters:
    -----------
    df : pd.DataFrame
        The input DataFrame, which should be sorted by time. It must contain
        the column specified in `z_column`.
    z_column : str, optional
        The name of the column containing the primary data to be averaged,
        by default 'z'.
    window_size : int, optional
        The number of rows to include in each aggregation window, by default 10.

    Returns:
    --------
    pd.DataFrame
        A new, downsampled DataFrame. The 'x' and 'y' columns, if they
        existed, will have been dropped.
    """
    if z_column not in df.columns:
        raise ValueError(f"Column '{z_column}' not found in DataFrame")
    
    # store initial row count for reporting
    initial_rows = len(df)
    
    # drop spatial x and y columns if they exist, as they are not being aggregated
    df_clean = df.drop(columns=['x', 'y'], errors='ignore')
    
    # downsample by averaging every `window_size` rows.
    # this creates non-overlapping windows.
    df_clean['_group'] = np.arange(len(df_clean)) // window_size
    
    # aggregation logic
    agg_funcs = {
        z_column: 'mean',
        **{col: 'first' for col in df_clean.columns if col not in [z_column, '_group']}
    }
    
    df_processed = df_clean.groupby('_group').agg(agg_funcs).reset_index(drop=True)
    
    """
    # report the results of the downsampling
    final_rows = len(df_processed)
    if initial_rows > 0:
        reduction_percentage = (1 - final_rows / initial_rows) * 100
        print(f"\n--- Downsampling Summary ---")
        print(f"Initial rows: {initial_rows:,}")
        print(f"Final rows:   {final_rows:,}")
        print(f"Data reduction: {reduction_percentage:.1f}%")
    """
    return df_processed




def clean_and_feature_engineer_lidar(raw_lidar_df: pd.DataFrame) -> pd.DataFrame:
    """
    Processes raw, multi-scan LiDAR data into a feature-rich, aggregated DataFrame.

    This function performs a complete cleaning and feature engineering pipeline:
    1. Groups the raw point cloud by 'datetime' to process each scan individually.
    2. For each scan, it uses Open3D to:
        a. Downsample the point cloud to improve performance.
        b. Segment the ground plane using the RANSAC algorithm.
        c. Remove statistical outliers from the identified ground plane.
    3. Aggregates the cleaned ground points for each scan to create summary
       features (min, mean, std, range) for all three axes (x, y, and z).
    4. Returns a final DataFrame where each row corresponds to a single LiDAR
       scan, ready to be merged with other data sources.

    Args:
        raw_lidar_df (pd.DataFrame): The input DataFrame containing raw LiDAR
                                     point cloud data with 'datetime', 'x',
                                     'y', and 'z' columns.

    Returns:
        pd.DataFrame: A DataFrame with one row per timestamp, containing
                      engineered features from the cleaned LiDAR data.
    """
    # group the raw data by each unique timestamp (i.e., each 10Hz scan)
    grouped = raw_lidar_df.groupby('datetime')

    processed_scans = []
    print("Starting LiDAR scan processing...")

    # loop through each individual scan
    for timestamp, scan_df in grouped:
        if scan_df.empty:
            continue

        points = scan_df[['x', 'y', 'z']].values

        # 3D Processing with Open3D
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # Voxel Downsampling
        downsampled_pcd = pcd.voxel_down_sample(voxel_size=0.1)

        # RANSAC Ground Plane Segmentation
        plane_model, inlier_indices = downsampled_pcd.segment_plane(
            distance_threshold=0.2, ransac_n=3, num_iterations=1000
        )
        ground_pcd = downsampled_pcd.select_by_index(inlier_indices)

        if not ground_pcd.has_points():
            continue # Skip scans where no ground plane was found

        # Statistical Outlier Removal
        cleaned_ground_pcd, _ = ground_pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )

        cleaned_points = np.asarray(cleaned_ground_pcd.points)
        
        if cleaned_points.shape[0] > 0:
            # Feature Engineering ---
            features = {
                'datetime': timestamp,
                'lidar_z_min': cleaned_points[:, 2].min(),
                'lidar_z_mean': cleaned_points[:, 2].mean(),
                'lidar_z_std': cleaned_points[:, 2].std(),
                'lidar_x_range': cleaned_points[:, 0].max() - cleaned_points[:, 0].min(),
                'lidar_y_range': cleaned_points[:, 1].max() - cleaned_points[:, 1].min(),
                'point_count': cleaned_points.shape[0]
            }
            processed_scans.append(features)

    print("LiDAR processing complete.")
    # combine the features from all scans into a single DataFrame
    return pd.DataFrame(processed_scans)




def create_model_dataframe(processed_lidar_df: pd.DataFrame,
                             gps_df: pd.DataFrame,
                             dted_df: pd.DataFrame) -> pd.DataFrame:
    """
    Consolidates processed LiDAR, GPS, and DTED data into a single DataFrame.

    This function prepares the final dataset for a machine learning model by
    performing time-based merges. It uses the processed LiDAR data as the base
    timeline and aligns the GPS (target) and DTED (predictor) data to it by
    finding the nearest timestamp for each LiDAR scan.

    Args:
        processed_lidar_df (pd.DataFrame): The feature-engineered DataFrame from
                                           the LiDAR data, with one row per scan.
                                           Must have a 'datetime' column.
        gps_df (pd.DataFrame): DataFrame containing the GPS data. Must have
                               'datetime' and 'altitude_agl' columns.
        dted_df (pd.DataFrame): DataFrame containing the DTED data. Must have
                                'datetime' and 'elevation_baselined' columns.

    Returns:
        pd.DataFrame: A single, merged DataFrame ready for model fitting,
                      containing all features and the target variable, with
                      any rows with missing values dropped.
    """
 
    # all DataFrames are sorted by 'datetime' for merge_asof
    lidar_features_df = processed_lidar_df.sort_values('datetime')
    gps_df_sorted = gps_df.sort_values('datetime')
    dted_df_sorted = dted_df.sort_values('datetime')

    # merge the GPS data (containing the target variable) into the LiDAR features.
    model_df = pd.merge_asof(
        left=lidar_features_df,
        right=gps_df_sorted[['datetime', 'altitude_agl']],
        on='datetime',
        direction='nearest'
    )

    # merge the DTED data (predictor) into the result of the first merge.
    model_df = pd.merge_asof(
        left=model_df,
        right=dted_df_sorted[['datetime', 'elevation_baselined']],
        on='datetime',
        direction='nearest'
    )

    # drop rows with missing values 
    initial_rows = len(model_df)
    model_df.dropna(inplace=True)
    final_rows = len(model_df)

    if initial_rows > final_rows:
        print(f"Dropped {initial_rows - final_rows} rows with missing values after merging.")

    return model_df


def train_evaluate_rf_model(final_model_df: pd.DataFrame, 
                              param_grid: dict, 
                              train_split_ratio: float = 0.7) -> tuple:
    """
    Trains, tunes, and evaluates a Random Forest Regressor on time-series data.

    This function encapsulates the entire machine learning workflow:
    1. Splits the data chronologically into training and testing sets.
    2. Visualizes the TimeSeriesSplit cross-validation strategy.
    3. Performs hyperparameter tuning using GridSearchCV on the training set.
    4. Evaluates the best model on the held-out test set.
    5. Prints a summary of the best parameters and performance metrics.

    Args:
        final_model_df (pd.DataFrame): The complete, merged DataFrame ready for modeling.
        param_grid (dict): A dictionary of hyperparameters for the grid search.
        train_split_ratio (float): The proportion of data to use for the training set.

    Returns:
        tuple: A tuple containing:
            - best_model (RandomForestRegressor): The trained and tuned model.
            - results_df (pd.DataFrame): DataFrame with test set predictions.
            - metrics (dict): A dictionary of the final performance metrics.
    """
    # --- TRAINING / TEST SETS: split dataset for training and testing ---

    # calculate the split point 
    split_point = int(len(final_model_df) * train_split_ratio)

    # split the DataFrame chronologically
    train_df = final_model_df.iloc[:split_point]
    test_df = final_model_df.iloc[split_point:]

    # create the training and testing sets
    X_train = train_df.drop(columns=['datetime', 'altitude_agl'])
    y_train = train_df['altitude_agl']
    X_test = test_df.drop(columns=['datetime', 'altitude_agl'])
    y_test = test_df['altitude_agl']

    print("--- Data Split Summary ---")
    print(f"Training set size: {len(X_train)} samples")
    print(f"Test set size:     {len(X_test)} samples\n")

    # --- TEST / TRAIN VISUALIZATION: check the cross-fold validation splits ---

    tscv = TimeSeriesSplit(n_splits=5)

    print("--- Time Series Cross-Validation Splits (on Training Data) ---")
    fig, ax = plt.subplots(figsize=(12, 3))
    for i, (train_index, test_index) in enumerate(tscv.split(X_train)):
        print(f"Fold {i+1}: Train indices: {train_index[0]} to {train_index[-1]}, Test indices: {test_index[0]} to {test_index[-1]}")
        ax.scatter(train_index, [i] * len(train_index), c='blue', marker='_', s=100, lw=5, label='Train' if i == 0 else "")
        ax.scatter(test_index, [i] * len(test_index), c='orange', marker='_', s=100, lw=5, label='Test' if i == 0 else "")
    ax.set_title('Time Series Cross-Validation Folds on Training Data')
    ax.set_xlabel('Data Index (from Training Set)')
    ax.set_ylabel('CV Fold')
    ax.legend()
    plt.show()

    # --- HYPERPARAMETER TUNING: use grid search cross-validation ---

    model = RandomForestRegressor(random_state=42)
    grid_search = GridSearchCV(model, param_grid=param_grid, cv=tscv, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    # store best model 
    best_model = grid_search.best_estimator_

    # generate predictions using best model 
    predictions = best_model.predict(X_test)

    # --- PLOT PREDICTIONS ---

    results_df = test_df.copy()
    # add the model's predictions as a new column
    results_df['predicted_altitude'] = predictions
    
    # (The actual plotting is done outside the function using the returned results_df)

    # --- MODEL STATISTICS: display the results of the model ---

    # Mean Absolute Error 
    mae_test = mean_absolute_error(y_test, predictions)
    # Root Mean Squared Error (RMSE)
    mse_test = mean_squared_error(y_test, predictions)
    rmse_test = np.sqrt(mse_test)
    # R-squared (R²) Score
    r2_test = r2_score(y_test, predictions)
    
    metrics = {
        'mae': mae_test,
        'rmse': rmse_test,
        'r2_score': r2_test
    }

    print("\n--- Model Evaluation Summary ---")
    print(f"Best parameters found: {grid_search.best_params_}")
    print(f"Mean Absolute Error (MAE) on Test Set: {mae_test:.4f}")
    print(f"Root Mean Squared Error (RMSE) on Test Set: {rmse_test:.4f}")
    print(f"R-squared (R²) on Test Set: {r2_test:.4f}")
    
    return best_model, results_df, metrics



