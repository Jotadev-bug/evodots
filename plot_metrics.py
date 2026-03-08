import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from stable_baselines3.common import results_plotter
from stable_baselines3.common.results_plotter import load_results, ts2xy

def plot_results(log_folder, title="Learning Curve"):
    """
    Plots the results of a training run using SB3's plotter, and saves it.
    """
    print(f"Reading logs from {log_folder}...")
    
    # Load the results from the monitor CSV files
    try:
        x, y = ts2xy(load_results(log_folder), 'timesteps')
    except Exception as e:
        print(f"Error reading logs (make sure training has finished at least one episode): {e}")
        return

    fig = plt.figure(title)
    plt.plot(x, y, label="Episodic Reward")
    
    # Calculate a moving average
    window_size = 50
    if len(y) > window_size:
        y_smoothed = pd.Series(y).rolling(window=window_size, min_periods=window_size).mean()
        plt.plot(x, y_smoothed, label=f"Moving Average ({window_size} eps)", color='red')

    plt.xlabel('Number of Timesteps')
    plt.ylabel('Rewards')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    os.makedirs("plots", exist_ok=True)
    plot_path = "plots/learning_curve.png"
    plt.savefig(plot_path)
    print(f"Plot saved successfully to {plot_path}")
    
    plt.show()

if __name__ == '__main__':
    log_dir = "logs"
    plot_results(log_dir, "PPO Training - Survival & Curriculum")
