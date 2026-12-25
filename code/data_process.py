import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans

from raw_io import read_csv


def parse_preprocessing_args(parser):
    parser.add_argument("--n_clusters", type=int, required=True, help="K-means clusters")
    parser.add_argument("--edge_sec", type=float, required=True, help="Half-window in seconds")
    parser.add_argument("--all_air", type=int, choices=(0, 1), required=True,
                        help="0: detrend, 1: skip detrending")
    args = parser.parse_args()
    if args.n_clusters < 1 or not np.isfinite(args.edge_sec) or args.edge_sec < 0:
        parser.error("Expected a positive cluster count and a finite nonnegative half-window")
    return args


def read_all_csvs(folder_path):
    csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    dfs = []
    for file in csv_files:
        dfs.append(read_csv(file))
    return dfs, csv_files


def split_and_normalize(df, period_length=20, air_sec=10, all_air=False):
    periods = []
    max_time = df['TIME(S)'].max()

    for start in np.arange(0, max_time, period_length):
        end = start + period_length
        period = df[(df['TIME(S)'] >= start) & (df['TIME(S)'] < end)].copy()
        if period.empty:
            continue

        actual_duration = period['TIME(S)'].max() - period['TIME(S)'].min()
        if actual_duration < period_length * 0.8:
            continue

        period['R(OHM)_norm'] = (period['R(OHM)'] - period['R(OHM)'].min()) / \
                                (period['R(OHM)'].max() - period['R(OHM)'].min())

        if all_air:
            period['R(OHM)_detrended'] = period['R(OHM)_norm']
            periods.append(period)
            continue

        air_mask = period['TIME(S)'] < start + air_sec
        t_air = period.loc[air_mask, 'TIME(S)'].values
        y_air = period.loc[air_mask, 'R(OHM)_norm'].values

        if len(t_air) < 2:
            continue
        try:
            coeffs = np.polyfit(t_air - t_air[0], y_air, deg=1)
            t_full = period['TIME(S)'].values - t_air[0]
            trend = np.polyval(coeffs, t_full)
            period['R(OHM)_detrended'] = period['R(OHM)_norm'] - trend
            periods.append(period)
        except Exception:
            continue

    return periods


def align_time(df, target_len=500, sigma=1.0):
    t = df['TIME(S)'].values - df['TIME(S)'].iloc[0]
    y = df['R(OHM)_detrended'].values
    t_new = np.linspace(0, t[-1], target_len)
    y_new = np.interp(t_new, t, y)
    y_smooth = gaussian_filter1d(y_new, sigma=sigma)
    return pd.DataFrame({'TIME(S)': t_new, 'R(OHM)_detrended': y_smooth})


def remove_anomaly_10s_window(df, file, n_clusters, edge_sec, *, z_filter=True):
    df = df.copy()
    df['diff'] = df['R(OHM)'].diff().abs().fillna(0)

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto').fit(df[['diff']])
    df['cluster'] = kmeans.labels_
    centers = kmeans.cluster_centers_.flatten()
    normal_label = int(np.argmin(np.abs(centers)))
    is_outlier = df['cluster'] != normal_label

    for beat_t in np.arange(10, df['TIME(S)'].max() + 10, 10):
        low, high = beat_t - edge_sec, beat_t + edge_sec
        mask_window = (df['TIME(S)'] >= low) & (df['TIME(S)'] <= high)
        window_df = df[mask_window].copy()
        if window_df.empty:
            continue

        left_val = window_df['R(OHM)'].iloc[0]
        right_val = window_df['R(OHM)'].iloc[-1]
        low_bound, high_bound = (min(left_val, right_val), max(left_val, right_val))
        cond_outlier = (df['R(OHM)'] < low_bound) | (df['R(OHM)'] > high_bound)
        outlier_in_win = df[is_outlier.loc[df.index] & mask_window & cond_outlier]
        if outlier_in_win.empty:
            continue

        t_start = outlier_in_win['TIME(S)'].min()
        t_end = outlier_in_win['TIME(S)'].max()

        mask_bad = (df['TIME(S)'] >= t_start) & (df['TIME(S)'] <= t_end)
        df = df[~mask_bad]

        if not z_filter:
            continue
        window_df['z_score'] = (window_df['R(OHM)'] - window_df['R(OHM)'].mean()) / window_df['R(OHM)'].std()
        window_df = window_df[np.abs(window_df['z_score']) < 3]
        df.loc[mask_window, 'R(OHM)'] = window_df['R(OHM)']

    return df.reset_index(drop=True)[['TIME(S)', 'R(OHM)']]


def preprocess_data(dfs, csv_files, n_clusters, edge_sec, period_length=20, time_length=500, *, all_air, drop_filtered=False):
    all_periods = []
    for df, file in zip(dfs, csv_files):
        file = file.split('/')[-1]
        df = remove_anomaly_10s_window(df, file, n_clusters, edge_sec=edge_sec)
        if drop_filtered:
            df = df.dropna(subset=["R(OHM)"]).reset_index(drop=True)
        periods = split_and_normalize(df, period_length, all_air=all_air)
        for period in periods:
            period = align_time(period, target_len=time_length)
            all_periods.append(period)
    return all_periods


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gas", default="H2S", choices=["H2S", "CH4", "CO2", "AIR"])
    args = parse_preprocessing_args(parser)
    gas = args.gas
    dfs, files = read_all_csvs(f"data/raw_data/{gas}")
    periods = preprocess_data(dfs, files, args.n_clusters, args.edge_sec, all_air=args.all_air)
    os.makedirs(f'data/{gas}/', exist_ok=True)
    for i, period in enumerate(periods):
        period.to_csv(f'data/{gas}/period_{i+1:03d}.csv', index=False)
    print(f"[{gas}] {len(periods)} periods saved to data/{gas}/")
