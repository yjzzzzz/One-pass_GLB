#!/usr/bin/env python3
"""
Consolidated synthetic data experiments script for GLM Bandit algorithms.
Supports both Logistic and Poisson models with configurable parameters.
"""

import sys
import os
import argparse
import pickle
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from environment import GLMBandit
from utils_exp import simulate, plot_regret


def get_algorithm_list(model):
    """Get the appropriate algorithm list based on the model type."""
    if model.lower() == 'logistic':
        return ['GLBOMD', 'RS-GLinUCB', 'OFUGLB', 'EcoLog', 'OFULog-r', 'GLOC', 'GLM-UCB']
    elif model.lower() == 'poisson':
        return ['GLBOMD', 'RS-GLinUCB', 'OFUGLB', 'GLM-UCB', 'GLOC']
    else:
        raise ValueError(f"Unsupported model: {model}. Choose 'logistic' or 'poisson'.")


def run_experiment(model, algorithms, num_trials, d, S, K, T, seed=109832, output_dir="Results"):
    """
    Run a single experiment with the given parameters.
    
    Args:
        model: Model type ('logistic' or 'poisson')
        algorithms: List of algorithm names to test
        num_trials: Number of trials to run
        d: Dimension of theta (parameter vector)
        S: Theta norm (strength parameter)
        K: Number of arms
        T: Horizon length
        seed: Random seed
        output_dir: Output directory for results
    """
    # Create output directory if it doesn't exist
    model_dir = Path(output_dir) / model.lower()
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure environment
    config = {
        "full_norm": True,
        "seed": seed,
        "model": model.title(),
        "theta_dim": d,
        "num_arms": K,
        "theta_norm": S,
        "horizon_length": T
    }
    
    # Create environment
    print(f"Creating {model} bandit environment...")
    print(f"Parameters: d={d}, K={K}, T={T}, S={S}")
    env = GLMBandit(config=config)
    print(f'Kappa = {env.kappa}')
    print(f'Theta = {env.theta}')
    
    # Run simulation
    print(f"Running simulation with {num_trials} trials...")
    regret_dict = simulate(num_trials, env, algorithms, 0.01)
    
    # Save results
    result_filename = f"regret_d{d}_K{K}_T{T}_S{S}_trials{num_trials}"
    pickle_path = model_dir / f"{result_filename}.pkl"
    pdf_path = model_dir / f"{result_filename}.pdf"
    
    with open(pickle_path, 'wb') as f:
        pickle.dump(regret_dict, f)
    print(f"Results saved to: {pickle_path}")
    
    # Plot results
    plot_regret(regret_dict, env.T, str(pdf_path))
    print(f"Plot saved to: {pdf_path}")
    
    return regret_dict


def main():
    """Main function to parse arguments and run experiments."""
    parser = argparse.ArgumentParser(
        description="Run GLM Bandit experiments with synthetic data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--model", 
        type=str, 
        choices=['logistic', 'poisson'],
        required=True,
        help="Model type: 'logistic' or 'poisson'"
    )
    
    # Optional arguments with defaults
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs='*',
        default=None,
        help="List of algorithms to test (default: all algorithms for the model)"
    )
    
    parser.add_argument(
        "--num-trials",
        type=int,
        default=10,
        help="Number of trials to run"
    )
    
    parser.add_argument(
        "-d", "--dimension",
        type=int,
        default=5,
        help="Dimension of parameter vector theta"
    )
    
    parser.add_argument(
        "-S", "--theta-norm",
        type=float,
        default=3.0,
        help="Norm of parameter vector theta"
    )
    
    parser.add_argument(
        "-K", "--arms",
        type=int,
        default=20,
        help="Number of arms"
    )
    
    parser.add_argument(
        "-T", "--horizon",
        type=int,
        default=3000,
        help="Time horizon"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=109832,
        help="Random seed"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="Results",
        help="Output directory for results"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Get algorithms list
    if args.algorithms is None:
        algorithms = get_algorithm_list(args.model)
    else:
        algorithms = args.algorithms
    
    print("=" * 60)
    print("GLM Bandit Experiment")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Algorithms: {algorithms}")
    print(f"Number of trials: {args.num_trials}")
    print(f"Dimension (d): {args.dimension}")
    print(f"Theta norm (S): {args.theta_norm}")
    print(f"Number of arms (K): {args.arms}")
    print(f"Horizon (T): {args.horizon}")
    print(f"Seed: {args.seed}")
    print("=" * 60)
    
    # Run experiment
    regret_dict = run_experiment(
        model=args.model,
        algorithms=algorithms,
        num_trials=args.num_trials,
        d=args.dimension,
        S=args.theta_norm,
        K=args.arms,
        T=args.horizon,
        seed=args.seed,
        output_dir=args.output_dir
    )
    
    print("Experiment completed successfully!")


if __name__ == "__main__":
    main()