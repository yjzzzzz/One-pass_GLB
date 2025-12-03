# GLM Bandit Experiments Usage Examples

The `run_experiments.py` script consolidates synthetic data experiments for GLM Bandit algorithms. Here are some usage examples:

## Basic Usage

### Logistic Bandit with Default Parameters
```bash
python run_experiments.py --model logistic
```
This runs a logistic bandit experiment with:
- All logistic algorithms: GLBOMD, RS-GLinUCB, OFUGLB, EcoLog, OFULog-r, GLOC, GLM-UCB
- 10 trials
- Dimension d=5, Arms K=20, Horizon T=3000, Theta norm S=3.0

### Poisson Bandit with Default Parameters
```bash
python run_experiments.py --model poisson
```
This runs a poisson bandit experiment with:
- All poisson algorithms: GLBOMD, RS-GLinUCB, OFUGLB, GLM-UCB, GLOC

## Custom Parameters

### Vary Theta Norm (S)
```bash
# Test different theta norms
python run_experiments.py --model logistic -S 3.0
python run_experiments.py --model logistic -S 5.0
python run_experiments.py --model logistic -S 7.0
python run_experiments.py --model logistic -S 9.0
```

### Vary Dimension and Arms
```bash
# Higher dimensional problem
python run_experiments.py --model logistic -d 10 -K 50

# Lower dimensional problem  
python run_experiments.py --model logistic -d 3 -K 10
```

### Vary Horizon
```bash
# Longer horizon
python run_experiments.py --model logistic -T 5000

# Shorter horizon
python run_experiments.py --model logistic -T 1000
```

### Specific Algorithms Only
```bash
# Test only specific algorithms
python run_experiments.py --model logistic --algorithms GLBOMD OFUGLB GLM-UCB

# Test single algorithm
python run_experiments.py --model poisson --algorithms GLBOMD
```

### More Trials for Better Statistics
```bash
# Run 50 trials for more reliable results
python run_experiments.py --model logistic --num-trials 50
```

## Reproducing Notebook Experiments

### Logistic Bandit Experiments (like logb_all.ipynb)
```bash
# S=3.0
python run_experiments.py --model logistic -S 3.0 --num-trials 10 -T 3000

# S=5.0  
python run_experiments.py --model logistic -S 5.0 --num-trials 10 -T 3000

# S=7.0
python run_experiments.py --model logistic -S 7.0 --num-trials 10 -T 3000

# S=9.0
python run_experiments.py --model logistic -S 9.0 --num-trials 10 -T 3000
```

### Poisson Bandit Experiments (like poisson_all.ipynb)
```bash
# S=3.0
python run_experiments.py --model poisson -S 3.0 --num-trials 10 -T 3000

# S=5.0
python run_experiments.py --model poisson -S 5.0 --num-trials 10 -T 3000

# S=7.0  
python run_experiments.py --model poisson -S 7.0 --num-trials 10 -T 3000

# S=9.0
python run_experiments.py --model poisson -S 9.0 --num-trials 10 -T 3000
```

## Output

Results are saved in the `Results/` directory:
- `Results/logistic/` for logistic bandit results
- `Results/poisson/` for poisson bandit results

Each experiment generates:
- `.pkl` file: Pickle file with regret dictionary for further analysis
- `.pdf` file: Plot of regret curves

File naming format: `regret_d{d}_K{K}_T{T}_S{S}_trials{num_trials}.{ext}`

## Help

For full parameter documentation:
```bash
python run_experiments.py --help
```