#!/usr/bin/env python3
"""
Covertype dataset experiments script for GLM Bandit algorithms.
Uses real-world data with configurable parameters.
"""

import sys
import os
import argparse
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from glbexp.algorithms.ecolog import EcoLog
from glbexp.algorithms.gloc import Gloc
from glbexp.algorithms.glm_ucb import GlmUCB
from glbexp.algorithms.rs_glinucb import RS_GLinUCB
from glbexp.algorithms.ofu_logr import OFULogr
from glbexp.algorithms.glb_omd import GLBOMD
from glbexp.algorithms.ofuglb import OFUGLB

from utils_exp import plot_comparison, run_simulation, plot_covertype_time_comparison_log, get_combined_stats, plot_algorithm_performance


def load_and_preprocess_data(data_path, target_class=2, num_features=10, random_state=7):
    """
    Load and preprocess the covertype dataset.
    
    Args:
        data_path: Path to covtype.data file
        target_class: Which class to use as positive (default: 2)
        num_features: Number of features to use (default: 10)
        random_state: Random state for reproducibility
        
    Returns:
        X_scaled: Scaled feature matrix
        y_binary: Binary target (1 if target_class, 0 otherwise)
        data_info: Dictionary with dataset information
    """
    print(f"Loading data from: {data_path}")
    
    # Load data
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    
    df = pd.read_csv(data_path, header=None)
    print(f"Dataset shape: {df.shape}")
    
    # Separate features and target
    X = df.iloc[:, :num_features].values  # Use first num_features numerical features
    y = df.iloc[:, 54].values   # Target class (1-7)
    
    # Create binary target
    y_binary = (y == target_class).astype(int)
    print(f"Binary target distribution: {np.bincount(y_binary)}")
    print(f"Positive class ratio: {y_binary.mean():.4f}")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    data_info = {
        'num_samples': len(df),
        'num_features': num_features,
        'target_class': target_class,
        'positive_ratio': y_binary.mean(),
        'feature_names': [f'feature_{i}' for i in range(num_features)]
    }
    
    return X_scaled, y_binary, data_info


def create_arms_from_clustering(X_scaled, y_binary, K=60, random_state=7):
    """
    Create arms using K-means clustering on the feature space.
    
    Args:
        X_scaled: Scaled feature matrix
        y_binary: Binary target vector
        K: Number of clusters/arms
        random_state: Random state for K-means
        
    Returns:
        arms: Normalized arm feature vectors
        expected_rewards: Expected rewards for each arm
        arm_info: Dictionary with arm information
    """
    print(f"Creating {K} arms using K-means clustering...")
    
    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=K, random_state=random_state, n_init='auto')
    kmeans.fit(X_scaled)
    labels = kmeans.labels_
    
    # Use cluster centers as arm features
    arms = kmeans.cluster_centers_
    
    # Normalize arms to be bounded by 1
    L = np.max(np.linalg.norm(arms, axis=1))
    arms = arms / L
    print(f"Arms normalized by factor L = {L:.4f}")
    
    # Calculate expected rewards for each arm (proportion of positive class in each cluster)
    expected_rewards = np.array([
        y_binary[labels == i].mean() if np.any(labels == i) else 0 
        for i in range(K)
    ])
    
    max_expected_reward = expected_rewards.max()
    min_expected_reward = expected_rewards.min()
    
    print(f"Expected rewards range: [{min_expected_reward:.4f}, {max_expected_reward:.4f}]")
    
    arm_info = {
        'num_arms': K,
        'normalization_factor': L,
        'max_expected_reward': max_expected_reward,
        'min_expected_reward': min_expected_reward,
        'cluster_sizes': [np.sum(labels == i) for i in range(K)]
    }
    
    return arms, expected_rewards, arm_info


def get_algorithm_dict(arms, algorithms=None, T=1000, delta=0.01, kappa=200, R=1.0, S=6, model='Logistic'):
    """
    Create dictionary of algorithm instances.
    
    Args:
        arms: Array of arm features
        algorithms: List of algorithm names (default: all)
        T: Time horizon
        delta: Confidence parameter
        kappa: Regularization parameter
        R: Reward range
        S: Maximum arm norm
        model: GLM model type
        
    Returns:
        Dictionary of algorithm instances
    """
    available_algorithms = {
        'GLBOMD': lambda: GLBOMD(arms, kappa=kappa, R=R, S=S, model=model, delta=delta, scaling=4.0),
        'OFUGLB': lambda: OFUGLB(arms, kappa=kappa, R=R, S=S, model=model, T=T, delta=delta, scaling=2.0),
        'RS-GLinUCB': lambda: RS_GLinUCB(arms, kappa=kappa, R=R, S=S, model=model, T=T, delta=delta, scaling=4.0),
        'EcoLog': lambda: EcoLog(arms, kappa=kappa, R=R, S=S, model=model, delta=delta, scaling=4.0),
        'OFULog-r': lambda: OFULogr(arms, kappa=kappa, R=R, S=S, model=model, delta=delta, scaling=2.0),
        'GLOC': lambda: Gloc(arms, kappa=kappa, R=R, S=S, model=model, delta=delta, scaling=4.0),
        'GLM-UCB': lambda: GlmUCB(arms, kappa=kappa, R=R, S=S, model=model, T=T, delta=delta, scaling=4.0)
    }
    
    if algorithms is None:
        algorithms = list(available_algorithms.keys())
    
    # Create full names for algorithms (matching notebook style)
    name_mapping = {
        'GLBOMD': 'GLB-OMD (Our work)',
        'OFUGLB': 'OFUGLB (Lee et al. 2024)',
        'RS-GLinUCB': 'RS-GLinUCB (Sawarni et al. 2024)',
        'EcoLog': 'ECOLog (Faury et al. 2022)',
        'OFULog-r': 'OFULog-r (Abeille et al. 2021)',
        'GLOC': 'GLOC (Jun et al. 2017)',
        'GLM-UCB': 'GLM-UCB (Filippi et al. 2010)'
    }
    
    algorithm_dict = {}
    for algo_name in algorithms:
        if algo_name in available_algorithms:
            full_name = name_mapping[algo_name]
            algorithm_dict[full_name] = available_algorithms[algo_name]()
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")
    
    return algorithm_dict


def run_covertype_experiment(
    data_path,
    algorithms=None,
    num_trials=10,
    T=1000,
    K=60,
    target_class=2,
    num_features=10,
    delta=0.01,
    kappa=200,
    R=1.0,
    S=6,
    model='Logistic',
    random_state=7,
    output_dir="Results/real_data"
):
    """
    Run covertype experiment with the given parameters.
    
    Args:
        data_path: Path to covtype.data file
        algorithms: List of algorithm names to test
        num_trials: Number of trials to run
        T: Time horizon
        K: Number of arms/clusters
        target_class: Which forest cover type to use as positive class
        num_features: Number of features to use
        delta: Confidence parameter
        kappa: Regularization parameter
        R: Reward range
        S: Maximum parameter norm
        model: GLM model type
        random_state: Random seed
        output_dir: Output directory for results
        
    Returns:
        regret_results: Dictionary with regret results
        time_results: Dictionary with timing results
    """
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("COVERTYPE DATASET EXPERIMENT")
    print("=" * 80)
    
    # Load and preprocess data
    X_scaled, y_binary, data_info = load_and_preprocess_data(
        data_path, target_class=target_class, num_features=num_features, 
        random_state=random_state
    )
    
    # Create arms from clustering
    arms, expected_rewards, arm_info = create_arms_from_clustering(
        X_scaled, y_binary, K=K, random_state=random_state
    )
    
    # Get algorithm instances
    algorithm_dict = get_algorithm_dict(
        arms, algorithms=algorithms, T=T, delta=delta, kappa=kappa, 
        R=R, S=S, model=model
    )
    
    print(f"\nExperiment Parameters:")
    print(f"- Algorithms: {list(algorithm_dict.keys())}")
    print(f"- Number of trials: {num_trials}")
    print(f"- Time horizon: {T}")
    print(f"- Number of arms: {K}")
    print(f"- Target class: {target_class}")
    print(f"- Number of features: {num_features}")
    print(f"- Model: {model}")
    print(f"- Delta: {delta}")
    print(f"- Kappa: {kappa}")
    print(f"- R: {R}")
    print(f"- S: {S}")
    print("=" * 80)
    
    # Run simulation
    print("Starting simulation...")
    regret_results, time_results = run_simulation(
        algorithm_dict, arms, expected_rewards, arm_info['max_expected_reward'], T, num_trials
    )
    
    # Save results
    experiment_suffix = f"T{T}_K{K}_class{target_class}_feat{num_features}_trials{num_trials}"
    
    regret_file = output_path / f"regret_{experiment_suffix}.pkl"
    time_file = output_path / f"time_{experiment_suffix}.pkl"
    
    with open(regret_file, 'wb') as f:
        pickle.dump(regret_results, f)
    with open(time_file, 'wb') as f:
        pickle.dump(time_results, f)
    
    print(f"Results saved:")
    print(f"- Regret: {regret_file}")
    print(f"- Time: {time_file}")
    
    # Create plots
    label_mapping = {
        'GLB-OMD (Our work)': 'GLB-OMD',
        'OFUGLB (Lee et al. 2024)': 'OFUGLB',
        'RS-GLinUCB (Sawarni et al. 2024)': 'RS-GLinCB',
        'ECOLog (Faury et al. 2022)': 'ECOLog',
        'OFULog-r (Abeille et al. 2021)': 'OFULog-r',
        'GLOC (Jun et al. 2017)': 'GLOC',
        'GLM-UCB (Filippi et al. 2010)': 'GLM-UCB'
    }
    
    # Plot regret comparison
    regret_plot = output_path / f"regret_{experiment_suffix}.pdf"
    plot_comparison(regret_results, T, num_trials, filename=str(regret_plot))
    print(f"- Regret plot: {regret_plot}")
    
    # Plot time comparison
    time_plot = output_path / f"time_{experiment_suffix}.pdf"
    plot_covertype_time_comparison_log(time_results, num_trials, filename=str(time_plot), label_mapping=label_mapping)
    print(f"- Time plot: {time_plot}")
    
    # Combined performance plot
    algo_colors = {
        'GLB-OMD (Our work)': '#1f77b4',
        'OFUGLB (Lee et al. 2024)': '#e377c2',
        'RS-GLinUCB (Sawarni et al. 2024)': '#ff7f0e',
        'ECOLog (Faury et al. 2022)': '#2ca02c',
        'OFULog-r (Abeille et al. 2021)': '#8c564b',
        'GLOC (Jun et al. 2017)': '#d62728',
        'GLM-UCB (Filippi et al. 2010)': '#9467bd',
    }
    
    algo_styles = {
        'GLB-OMD (Our work)': '^',
        'OFUGLB (Lee et al. 2024)': 'D',
        'RS-GLinUCB (Sawarni et al. 2024)': 'd',
        'ECOLog (Faury et al. 2022)': 'h',
        'OFULog-r (Abeille et al. 2021)': 'H',
        'GLOC (Jun et al. 2017)': 'o',
        'GLM-UCB (Filippi et al. 2010)': 'P',
    }
    
    algs = get_combined_stats(regret_results, time_results, label_mapping)
    combined_plot = output_path / f"combined_{experiment_suffix}.pdf"
    plot_algorithm_performance(algs, algo_colors, algo_styles, (10, 6), str(combined_plot), label_mapping=label_mapping)
    print(f"- Combined plot: {combined_plot}")
    
    # Save experiment metadata
    metadata = {
        'data_info': data_info,
        'arm_info': arm_info,
        'experiment_params': {
            'algorithms': list(algorithm_dict.keys()),
            'num_trials': num_trials,
            'T': T,
            'K': K,
            'target_class': target_class,
            'num_features': num_features,
            'delta': delta,
            'kappa': kappa,
            'R': R,
            'S': S,
            'model': model,
            'random_state': random_state
        }
    }
    
    metadata_file = output_path / f"metadata_{experiment_suffix}.pkl"
    with open(metadata_file, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"- Metadata: {metadata_file}")
    
    return regret_results, time_results


def main():
    """Main function to parse arguments and run covertype experiments."""
    parser = argparse.ArgumentParser(
        description="Run GLM Bandit experiments on Covertype dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--data-path", 
        type=str, 
        default="covertype_dataset/covtype.data",
        help="Path to covtype.data file"
    )
    
    # Optional arguments with defaults
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs='*',
        default=None,
        help="List of algorithms to test (default: all algorithms)"
    )
    
    parser.add_argument(
        "--num-trials",
        type=int,
        default=10,
        help="Number of trials to run"
    )
    
    parser.add_argument(
        "-T", "--horizon",
        type=int,
        default=1000,
        help="Time horizon"
    )
    
    parser.add_argument(
        "-K", "--arms",
        type=int,
        default=60,
        help="Number of arms/clusters"
    )
    
    parser.add_argument(
        "--target-class",
        type=int,
        default=2,
        choices=range(1, 8),
        help="Forest cover type to use as positive class (1-7)"
    )
    
    parser.add_argument(
        "--num-features",
        type=int,
        default=10,
        help="Number of features to use from dataset"
    )
    
    parser.add_argument(
        "--delta",
        type=float,
        default=0.01,
        help="Confidence parameter"
    )
    
    parser.add_argument(
        "--kappa",
        type=float,
        default=200,
        help="Regularization parameter"
    )
    
    parser.add_argument(
        "--R",
        type=float,
        default=1.0,
        help="Reward range"
    )
    
    parser.add_argument(
        "--S",
        type=float,
        default=6,
        help="Maximum parameter norm"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="Logistic",
        choices=["Logistic"],
        help="GLM model type"
    )
    
    parser.add_argument(
        "--random-state",
        type=int,
        default=7,
        help="Random seed for reproducibility"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="Results/real_data",
        help="Output directory for results"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Run experiment
    regret_results, time_results = run_covertype_experiment(
        data_path=args.data_path,
        algorithms=args.algorithms,
        num_trials=args.num_trials,
        T=args.horizon,
        K=args.arms,
        target_class=args.target_class,
        num_features=args.num_features,
        delta=args.delta,
        kappa=args.kappa,
        R=args.R,
        S=args.S,
        model=args.model,
        random_state=args.random_state,
        output_dir=args.output_dir
    )
    
    print("\nCovertype experiment completed successfully!")


if __name__ == "__main__":
    main()