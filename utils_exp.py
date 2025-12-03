import numpy as np
from tqdm import tqdm
import time
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import t
from joblib import Parallel, delayed
matplotlib.rcParams['ps.useafm'] = True
matplotlib.rcParams['pdf.use14corefonts'] = True
# matplotlib.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'

from glbexp.algorithms.ecolog import EcoLog
from glbexp.algorithms.gloc import Gloc
from glbexp.algorithms.glm_ucb import GlmUCB
from glbexp.algorithms.rs_glinucb import RS_GLinUCB
from glbexp.algorithms.ofulogplus import OFULogPlus
from glbexp.algorithms.ofu_logr import OFULogr
from glbexp.algorithms.ofuglb import OFUGLB
from glbexp.algorithms.glb_omd import GLBOMD

algo_colors = {
    'GLB-OMD (Our work)': '#1f77b4',    # blue
    'OFUGLB (Lee et al. 2024)': '#e377c2',        # pink
    'RS-GLinUCB (Sawarni et al. 2024)': '#ff7f0e',    # orange
    'ECOLog (Faury et al. 2022)': '#2ca02c',        # green
    'OFULog-r (Abeille et al. 2021)': '#8c564b',     #brown 
    'GLOC (Jun et al. 2017)': '#d62728',          # red
    'GLM-UCB (Filippi et al. 2010)': '#9467bd',       # purple          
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

algo_patterns = {
    'GLB-OMD (Our work)': '/',
    'RS-GLinUCB (Sawarni et al. 2024)': '\\',
    'OFUGLB (Lee et al. 2024)': '|',
    'ECOLog (Faury et al. 2022)': '-',
    'GLOC (Jun et al. 2017)': '+',
    'GLM-UCB (Filippi et al. 2010)': 'x',
    'OFULog-r (Abeille et al. 2021)': 'o',
    }

def simulate(num_trials, env, algo_names_list, delta):
    regret_dict = {} 
    raw_regret_dict = {}
    
    for n in range(num_trials):
        algo_arr = []
        print('Simulating trial', n+1)
        for k in algo_names_list:
            if k == 'GLBOMD':
                algo = GLBOMD(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
            elif k == 'RS-GLinUCB':
                algo = RS_GLinUCB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)
            elif k == 'OFUGLB':
                algo = OFUGLB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)
            elif k == 'EcoLog':
                algo = EcoLog(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
            elif k == 'OFULog-r':
                algo = OFULogr(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
            elif k == 'GLOC':
                algo = Gloc(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
            elif k == 'GLM-UCB':
                algo = GlmUCB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)

            algo_arr.append(algo)
    
        for t in tqdm(range(env.T)):
            act_arr = [algo.play_arm() for algo in algo_arr]
            rewards, regrets, next_arm_set = env.step(act_arr)

            for j, algo in enumerate(algo_arr):                
                algo.update(rewards[j], regrets[j], next_arm_set)
        
        for algo in algo_arr:
            if algo.name not in raw_regret_dict:
                raw_regret_dict[algo.name] = []
            raw_regret_dict[algo.name].append(np.array(algo.regret_arr))
        
        env.reset()
    
    for algo_name in raw_regret_dict:
        all_regrets = np.stack(raw_regret_dict[algo_name])  # shape: (num_trials, T)
        mean_regret = np.mean(all_regrets, axis=0)
        std_regret = np.std(all_regrets, axis=0)
        regret_dict[algo_name] = {
            'mean': mean_regret,
            'std': std_regret,
            'raw': all_regrets
        }
    
    return regret_dict


def plot_regret(regret_data, T, filename=None, algo_colors=algo_colors, algo_styles=algo_styles,
                show_ci=True, confidence=0.99, markevery=0.1):
    """
    Plot regret curves for synthetic data.
    """
    # plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.facecolor'] = 'white'
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    T_arr = np.arange(1, T+1)

    for algo_name, data in regret_data.items():
        # Get styling
        color = algo_colors.get(algo_name, None) if algo_colors else None
        marker = algo_styles.get(algo_name, None) if algo_styles else None
        
        # Plot mean regret curve
        mean_regret = np.cumsum(data['mean'])
        ax.plot(T_arr, mean_regret, 
                label=algo_name,
                color=color,
                marker=marker,
                markevery=markevery,
                markersize=8,
                linewidth=2.5)
        
        # Add confidence interval if enabled
        if show_ci and 'raw' in data:
            all_regrets = data['raw']  # shape: (num_trials, T)
            cum_regrets = np.cumsum(all_regrets, axis=1)
            
            # Calculate CI
            n_trials = len(all_regrets)
            mean = np.mean(cum_regrets, axis=0)
            std = np.std(cum_regrets, axis=0)
            ci_width = std * t.ppf((1 + confidence)/2, n_trials-1) / np.sqrt(n_trials)
            
            ax.fill_between(T_arr, 
                          mean - ci_width, 
                          mean + ci_width,
                          color=color, 
                          alpha=0.15)

    # Styling
    ax.set_xlabel('Iterations', fontsize=18, labelpad=12, weight='medium', color='#333333')
    ax.set_ylabel('Regret', fontsize=18, labelpad=12, weight='medium', color='#333333')
    ax.tick_params(axis='both', which='major', labelsize=12, length=6, width=1.2, colors='#555555')
    
    ax.legend(fontsize=12, frameon=True, edgecolor='#444444', facecolor='white')
    ax.grid(True, linestyle=':', color='#aaaaaa', alpha=0.7)
    
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=600, bbox_inches='tight', facecolor='white')
    plt.show()

from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

def plot_regret_zoom_in(regret_data, T, filename=None, algo_colors=algo_colors, algo_styles=algo_styles,
                show_ci=True, confidence=0.99, markevery=0.1, 
                inset_range=None, inset_pos="center right"):
    """
    Plot regret curves with optional confidence intervals and inset for zooming.
    """
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.facecolor'] = 'white'
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    T_arr = np.arange(1, T+1)

    for algo_name, data in regret_data.items():
        color = algo_colors.get(algo_name, None) if algo_colors else None
        marker = algo_styles.get(algo_name, None) if algo_styles else None
        
        # Plot mean regret curve
        mean_regret = np.cumsum(data['mean'])
        line = ax.plot(T_arr, mean_regret, 
                       label=algo_name,
                       color=color,
                       marker=marker,
                       markevery=markevery,
                       markersize=8,
                       linewidth=2.5)
        
        # Add confidence interval if enabled
        if show_ci and 'raw' in data:
            all_regrets = data['raw']  # shape: (num_trials, T)
            cum_regrets = np.cumsum(all_regrets, axis=1)
            
            n_trials = len(all_regrets)
            mean = np.mean(cum_regrets, axis=0)
            std = np.std(cum_regrets, axis=0)
            ci_width = std * t.ppf((1 + confidence)/2, n_trials-1) / np.sqrt(n_trials)
            
            ax.fill_between(T_arr, 
                           mean - ci_width, 
                           mean + ci_width,
                           color=color, 
                           alpha=0.15)

    # Styling
    ax.set_xlabel('Iterations', fontsize=30, labelpad=12, weight='medium', color='#333333')
    ax.set_ylabel('Regret', fontsize=30, labelpad=12, weight='medium', color='#333333')
    ax.tick_params(axis='both', which='major', labelsize=25, length=6, width=1.2, colors='#555555')
    ax.legend(fontsize=14, frameon=True, edgecolor='#444444', facecolor='white')
    ax.grid(True, linestyle=':', color='#aaaaaa', alpha=0.7)

    # Add inset if requested
    inset_range = (0, T)
    if inset_range:
        xmin, xmax = inset_range
        axins = inset_axes(ax, width="35%",
                            height="35%",
                            loc=inset_pos,
                            bbox_to_anchor=(-0.03, -0.15, 1, 1),
                            bbox_transform=ax.transAxes
                        )
        
        for algo_name, data in regret_data.items():
            color = algo_colors.get(algo_name, None) if algo_colors else None
            marker = algo_styles.get(algo_name, None) if algo_styles else None
            
            mean_regret = np.cumsum(data['mean'])
            axins.plot(T_arr, mean_regret, 
                       color=color,
                       marker=marker,
                       markevery=markevery,
                       linewidth=1.5)
            
            if show_ci and 'raw' in data:
                all_regrets = data['raw']
                cum_regrets = np.cumsum(all_regrets, axis=1)
                mean = np.mean(cum_regrets, axis=0)
                std = np.std(cum_regrets, axis=0)
                ci_width = std * t.ppf((1 + confidence)/2, n_trials-1) / np.sqrt(n_trials)
                
                axins.fill_between(T_arr, 
                                  mean - ci_width, 
                                  mean + ci_width,
                                  color=color, 
                                  alpha=0.1)
        
        axins.set_xlim(xmin, xmax)
        ymin = 0
        ymax = 2000
        axins.set_ylim(ymin, ymax)
        
        # Add connecting lines
        mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="gray", linestyle="--")

    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=600, bbox_inches='tight', facecolor='white')
    plt.show()

def single_algo_multiple_runs_logb(env, algo_name, num_trials):
    delta = 0.01
    dur_arr = []
    for _ in range(num_trials):
        if algo_name == 'GLBOMD':
            algo = GLBOMD(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
        elif  algo_name == 'OFUGLB':
            algo = OFUGLB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)
        elif algo_name == 'RS-GLinUCB':
            algo = RS_GLinUCB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)
        elif algo_name == 'EcoLog':
            algo = EcoLog(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
        elif algo_name == 'OFULog-r':
            algo = OFULogr(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)     
        elif algo_name == 'GLOC':
            algo = Gloc(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
        elif algo_name == 'GLM-UCB':
            algo = GlmUCB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)
        
        start = time.monotonic_ns()
        for _ in range(env.T):
            a = algo.play_arm()
            r, reg, arms = env.step([a])
            algo.update(r[0], reg[0], arms)
        end = time.monotonic_ns()
        env.reset()
        dur_arr.append((end - start) / 1000000000.0)
    
    avg_dur = np.mean(dur_arr)
    std_dur = np.std(dur_arr)
    return algo.name, avg_dur, std_dur

def single_algo_multiple_runs_poisson(env, algo_name, num_trials):
    delta = 0.01
    dur_arr = []
    for _ in range(num_trials):
        if algo_name == 'RS-GLinUCB':
            algo = RS_GLinUCB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)
        elif algo_name == 'GLOC':
            algo = Gloc(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta)
        elif algo_name == 'GLM-UCB':
            algo = GlmUCB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta)
        elif  algo_name == 'OFUGLB':
            algo = OFUGLB(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, env.T, delta) 
        elif algo_name == 'GLBOMD':
            algo = GLBOMD(env.get_first_action_set(), env.kappa, env.R, env.S, env.model, delta) 
        
        start = time.monotonic_ns()
        for _ in range(env.T):
            a = algo.play_arm()
            r, reg, arms = env.step([a])
            algo.update(r[0], reg[0], arms)
        end = time.monotonic_ns()
        env.reset()
        dur_arr.append((end - start) / 1000000000.0)
    
    avg_dur = np.mean(dur_arr)
    std_dur = np.std(dur_arr)
    return algo.name, avg_dur, std_dur

def plot_time_comparison(df_mean, df_std, T, num_trials, model_type, filename, algo_colors):
    # plt.rcParams['font.family'] = 'DejaVu Sans'
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    algorithms = df_mean.columns
    
    colors = [algo_colors.get(algo, None) for algo in algorithms]
    
    df_mean.plot(kind='bar', ax=ax, yerr=df_std, 
                rot=0, capsize=5, color=colors)
    
    ax.set_ylabel('Execution Time (s)', fontsize=18)
    ax.tick_params(axis='x', labelsize=12)
    ax.grid(axis='y')
    
    # title = f'{model_type} with T = {T}, (avg of {num_trials} trials)'
    # ax.set_title(title, fontsize=16)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=600)
    plt.show()


def plot_time_comparison_log(df_mean, df_std, T, num_trials, model_type, filename, algo_colors=algo_colors, algo_styles=algo_styles, algo_patterns=algo_patterns):
    """
    Plot time comparison with logarithmic y-axis and algorithm-specific colors, markers, and patterns.
    """
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.facecolor'] = 'white'
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    algorithms = df_mean.columns
    x = np.arange(len(df_mean.index))
    width = 0.1  # Width of each bar
    
    # Plot bars with colors, error bars, and patterns
    for i, algo in enumerate(algorithms):
        color = algo_colors.get(algo, '#1f77b4')  # Default to blue if color not specified
        pattern = algo_patterns.get(algo, '//')  # Default to slash pattern if not specified
        bar = ax.bar(
            x + i * width, df_mean[algo], width, yerr=df_std[algo],
            color=color, edgecolor='#333333', linewidth=1.5, alpha=0.8,
            hatch=pattern
        )
    
    # Style adjustments
    # ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
    ax.set_xticks(x + (len(algorithms)-1)*0.1/2)
    
    # Automatically generate xticklabels from dataframe index
    xticklabels = []
    for idx in df_mean.index:
        if 'S =' in idx and '$\\kappa$' in idx:
            # If S and kappa are already in the index, use as is
            xticklabels.append(idx)
        elif 'kappa =' in idx:
            # Extract kappa value and format with LaTeX
            xticklabels.append(idx.replace('kappa =', '$\\kappa$ ='))
        else:
            # Default fallback - use index as is
            xticklabels.append(idx)
    
    ax.set_xticklabels(
        xticklabels,
        fontsize=22, weight='medium'
    )

    # ax.set_xlabel('Scenario', fontsize=30, weight='medium')
    ax.set_ylabel('Running Time (s)', fontsize=30, weight='medium')
    ax.set_yscale('log')
    # ax.set_title(f'{model_type} Model with T = {T}, (avg of {num_trials} trials)', fontsize=16)
    
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    ax.tick_params(axis='y', labelsize=25)
    
    # Remove top/right spines and adjust ticks
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis='y', length=6, width=1.2)
    
    # Add legend
    handles = []
    for algo in algorithms:
        handles.append(matplotlib.patches.Patch(
            label=algo,
            color=algo_colors.get(algo, 'black'),
            hatch=algo_patterns.get(algo, '//')
        ))
    ax.legend(handles=handles, fontsize=16, loc='upper left')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=600, bbox_inches='tight')
    plt.show()


def run_single_trial(trial_idx, algorithms, arms, expected_rewards, max_expected_reward, T, base_seed=9):
    np.random.seed(base_seed + trial_idx)

    run_algorithms = {algo_name: algo for algo_name, algo in algorithms.items()}
    
    run_cum_regret = {algo_name: np.zeros(T) for algo_name in algorithms}
    run_time = {algo_name: 0.0 for algo_name in algorithms} 

    for t in range(T):
        for algo_name, algo in run_algorithms.items():

            start_play = time.perf_counter()
            chosen_arm_index = algo.play_arm()
            play_time = time.perf_counter() - start_play
            run_time[algo_name] += play_time

            reward = np.random.binomial(1, expected_rewards[chosen_arm_index])
            regret = max_expected_reward - expected_rewards[chosen_arm_index]
            
            run_cum_regret[algo_name][t] = regret if t == 0 else run_cum_regret[algo_name][t-1] + regret

            start_update = time.perf_counter()
            algo.update(reward, regret, arms)
            update_time = time.perf_counter() - start_update
            run_time[algo_name] += update_time

        if t % (T // 10) == 0:
            print(f"[Trial {trial_idx}] Round {t}/{T}")
    
    return {
        'cum_regret': {algo_name: run_cum_regret[algo_name] for algo_name in algorithms},
        'time_usage': run_time
    }

def run_simulation(algorithms, arms, expected_rewards, max_expected_reward, T, num_trials, n_jobs=-1, base_seed=9):
    print("Starting simulation...")
    
    results_list = Parallel(n_jobs=n_jobs)(
        delayed(run_single_trial)(
            trial_idx, algorithms, arms, expected_rewards, max_expected_reward, T, base_seed
        )
        for trial_idx in range(num_trials)
    )

    cum_regret_results = {algo_name: [] for algo_name in algorithms}
    time_results = {algo_name: [] for algo_name in algorithms}

    for trial_result in results_list:
        for algo_name in algorithms:
            cum_regret_results[algo_name].append(trial_result['cum_regret'][algo_name])
            time_results[algo_name].append(trial_result['time_usage'][algo_name])

    for algo_name in algorithms:
        cum_regret_results[algo_name] = np.array(cum_regret_results[algo_name])
        time_results[algo_name] = np.array(time_results[algo_name])
    
    print("Simulation complete.")
    return cum_regret_results, time_results


def plot_comparison(results, T, num_trials, filename=None):
    """
    Plot cumulative regret comparison with confidence intervals
    Parameters:
    - results: Dictionary {'algo_name': numpy array of shape (num_trials, T)}
    - T: Time horizon
    - num_trials: Number of independent runs
    - filename: Optional output filename
    """
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.facecolor'] = 'white'
    
    fig, ax = plt.subplots(figsize=(10, 6))
    T_arr = np.arange(1, T+1)
    confidence = 0.99
    
    # Create plot points including the last step
    plot_points = np.linspace(0, T, 15, dtype=int)  # 15 evenly spaced points including start and end
    plot_points = plot_points[plot_points > 0]  # Remove 0 if present
    
    # Ensure the last point is exactly T
    if plot_points[-1] != T:
        plot_points = np.append(plot_points, T)

    for algo_name, cum_regrets in results.items():
        color = algo_colors.get(algo_name)
        marker = algo_styles.get(algo_name)
        
        # Calculate mean and confidence interval
        mean = np.mean(cum_regrets, axis=0)
        std = np.std(cum_regrets, axis=0)
        ci_width = std * t.ppf((1 + confidence)/2, num_trials-1) / np.sqrt(num_trials)
        
        # Plot main line
        ax.plot(plot_points, mean[plot_points-1],
        # ax.plot(T_arr, mean, 
               label=algo_name,
               color=color,
               marker=marker,
               markevery=0.05,
               markersize=8,
            #    fillstyle='none',
               markeredgewidth=0.5,
               linewidth=2.5
            #    linestyle=''
               )
        
        ax.plot(T, mean[-1],
            marker=marker,
            color=color,
            markersize=8,
            markeredgewidth=0.5)
        
        # # Plot confidence interval
        # ax.fill_between(T_arr,
        #               mean - ci_width,
        #               mean + ci_width,
        #               color=color,
        #               alpha=0.15)

        # ax.errorbar(plot_points, mean[plot_points-1],
        #             yerr=ci_width[plot_points-1],
        ax.errorbar(plot_points, mean[plot_points-1],
                    yerr=ci_width[plot_points-1],
                    fmt='none',  
                    ecolor=color,
                    elinewidth=1.5,
                    capsize=3,
                    alpha=0.7)
   
    # Styling
    ax.set_xlabel('Time Step', fontsize=18)
    ax.set_ylabel('Regret', fontsize=18)

    ax.tick_params(axis='both', which='major', labelsize=16, length=6, width=1.2, colors='#555555')  
    ax.legend(fontsize=16, frameon=True, edgecolor='#444444', facecolor='white')  
    ax.grid(True, linestyle=':', color='#aaaaaa', alpha=0.7)
    
    plt.tight_layout()
    ax.legend(fontsize=16, framealpha=1, loc='upper left')
    
    # Remove top/right spines
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    
    ax.set_ylim(0, max(np.max(np.mean(list(results.values()), axis=1)) * 1.1, 1))
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


def plot_covertype_time_comparison(time_results, num_trials, filename=None):
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.facecolor'] = 'white'
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    confidence = 0.99
    algo_names = list(time_results.keys())
    means = [np.mean(time_results[name]) for name in algo_names]
    stds = [np.std(time_results[name]) for name in algo_names]
    ci_widths = [t.ppf((1 + confidence)/2, num_trials-1) * s / np.sqrt(num_trials) 
                for s in stds]
    
    colors = [algo_colors[name] for name in algo_names]
    bars = ax.bar(algo_names, means, yerr=ci_widths, capsize=5, color=colors, alpha=0.8)
    
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.1*height,
                f'{mean:.2f}',
                ha='center', va='bottom', fontsize=12)
    
    ax.set_ylabel('Running Time (s)', fontsize=18)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


def rename_x_axis_labels(ax, label_mapping):
    """
    Rename the x-axis labels based on the provided mapping.
    """
    # Get the current labels
    current_labels = [item.get_text() for item in ax.get_xticklabels()]
    
    # Rename labels based on the mapping
    new_labels = [label_mapping.get(label, label) for label in current_labels]
    
    # Set the new labels
    ax.set_xticklabels(new_labels)


def plot_covertype_time_comparison_log(time_results, num_trials, filename=None, label_mapping=None):
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.facecolor'] = 'white'
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    confidence = 0.99
    algo_names = list(time_results.keys())
    means = [np.mean(time_results[name]) for name in algo_names]
    stds = [np.std(time_results[name]) for name in algo_names]
    ci_widths = [t.ppf((1 + confidence)/2, num_trials-1) * s / np.sqrt(num_trials) 
                for s in stds]
    
    colors = [algo_colors[name] for name in algo_names]
    bars = ax.bar(algo_names, means, yerr=ci_widths, capsize=5, color=colors, alpha=0.8)
    
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.1*height,
                f'{mean:.2f}',
                ha='center', va='bottom', fontsize=20)
    
    ax.set_ylabel('Running Time (s)', fontsize=28)
    ax.set_yscale('log')
    ax.tick_params(axis='x', rotation=40, labelsize=24)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='y', labelsize=28)

    if label_mapping is not None:
        rename_x_axis_labels(ax, label_mapping)
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

def plot_algorithm_performance(algs, algo_colors=algo_colors, algo_styles=algo_styles, figsize=(10, 6), filename = None, label_mapping=None):
    """
    Plot the regret and running time of different algorithms for cover-type data.
    """

    # Extract data for plotting
    display_algorithms = list(algs.keys())  # These are already mapped names from get_combined_stats
    
    # Create reverse mapping from display names to original names for color/style lookup
    if label_mapping is not None:
        reverse_mapping = {v: k for k, v in label_mapping.items()}
    else:
        reverse_mapping = {}
    
    plt.figure(figsize=figsize)

    for display_algo in display_algorithms:
        # Get original algorithm name for color/style lookup
        original_algo = reverse_mapping.get(display_algo, display_algo)
        
        plt.errorbar(algs[display_algo][0], algs[display_algo][1], 
                    xerr=np.sqrt(algs[display_algo][2])*2, yerr=np.sqrt(algs[display_algo][3])*6,
                    color=algo_colors[original_algo], marker=algo_styles[original_algo], 
                    capsize=4, 
                    elinewidth=2, 
                    capthick=2,
                    markersize=18) 

        annotefontsize = 18
        if display_algo == 'GLB-OMD':
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(55,15), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])
        elif display_algo == 'OFUGLB':
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(50,-30), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])
        elif display_algo == 'RS-GLinCB':
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(-20,25), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])
        elif display_algo == 'ECOLog':
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(0,25), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])
        elif display_algo == 'OFULog-r':
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(0,25), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])
        elif display_algo == 'GLOC':
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(40,-20), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])
        elif display_algo == 'GLM-UCB':
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(30,-55), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])
        else:
            plt.annotate(display_algo, (algs[display_algo][0], algs[display_algo][1]), 
                        textcoords="offset points", xytext=(10,10), ha='center', 
                        fontsize=annotefontsize, color=algo_colors[original_algo])

    plt.yscale('log')

    plt.xlabel('Regret', fontsize=30)
    plt.ylabel('Running Time (s)', fontsize=30)
    plt.xlim(0, 500)

    plt.grid(True, which='major', linestyle='-.', linewidth=0.5)
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

def extract_final_values(data_dict):
    return {algo: array[:, -1] for algo, array in data_dict.items()}
    
def calculate_stats(data_dict):
    return {
            algo: {
                'mean': np.mean(values),
                'variance': np.var(values)
            }
            for algo, values in data_dict.items()
        }

def get_combined_stats(regret_results, time_results, label_mapping=None):   
    final_regrets = extract_final_values(regret_results)
    final_times = time_results 
    
    regret_stats = calculate_stats(final_regrets)
    time_stats = calculate_stats(final_times)
    
    combined_stats = {
        algo: [
            regret_stats[algo]['mean'],
            time_stats[algo]['mean'],
            regret_stats[algo]['variance'],
            time_stats[algo]['variance']
        ]
        for algo in regret_stats.keys()
    }
    
    # Apply label mapping if provided
    if label_mapping is not None:
        combined_stats = {
            label_mapping.get(algo, algo): stats
            for algo, stats in combined_stats.items()
        }
    
    return combined_stats