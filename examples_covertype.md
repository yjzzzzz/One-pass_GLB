# Covertype Dataset Experiments Usage Examples

The `run_covertype_experiments.py` script runs GLM Bandit experiments on the real-world Covertype dataset. Here are comprehensive usage examples:

## Prerequisites

Make sure you have the covertype dataset available:
- Download from: https://archive.ics.uci.edu/ml/datasets/covertype
- Extract `covtype.data` to `covertype_dataset/` directory
- The script expects the file at `covertype_dataset/covtype.data` by default

## Basic Usage

### Default Experiment (Reproducing Notebook)
```bash
python run_covertype_experiments.py
```
This runs the default experiment with:
- All algorithms: GLBOMD, OFUGLB, RS-GLinUCB, EcoLog, OFULog-r, GLOC, GLM-UCB
- 10 trials
- Time horizon T=1000
- 60 arms/clusters (K=60)
- Target class 2 (forest cover type 2)
- 10 features
- Standard GLM parameters

### Quick Test Run
```bash
python run_covertype_experiments.py --num-trials 1 -T 100 -K 10
```

## Parameter Variations

### Different Target Classes
```bash
# Test different forest cover types as positive class
python run_covertype_experiments.py --target-class 1  # Spruce/Fir
python run_covertype_experiments.py --target-class 2  # Lodgepole Pine (default)
python run_covertype_experiments.py --target-class 3  # Ponderosa Pine
python run_covertype_experiments.py --target-class 4  # Cottonwood/Willow
python run_covertype_experiments.py --target-class 5  # Aspen
python run_covertype_experiments.py --target-class 6  # Douglas-fir
python run_covertype_experiments.py --target-class 7  # Krummholz
```

### Different Number of Arms/Clusters
```bash
# Fewer arms (faster experiments)
python run_covertype_experiments.py -K 30

# More arms (more complex environments)
python run_covertype_experiments.py -K 100

# Very few arms (for quick testing)
python run_covertype_experiments.py -K 5
```

### Different Feature Sets
```bash
# Use more features
python run_covertype_experiments.py --num-features 20

# Use fewer features  
python run_covertype_experiments.py --num-features 5

# Use all quantitative features (max: 54)
python run_covertype_experiments.py --num-features 54
```

### Different Time Horizons
```bash
# Shorter horizon (faster)
python run_covertype_experiments.py -T 500

# Longer horizon (more data)
python run_covertype_experiments.py -T 2000

# Very short for testing
python run_covertype_experiments.py -T 100
```

### Specific Algorithms Only
```bash
# Test only specific algorithms
python run_covertype_experiments.py --algorithms GLBOMD OFUGLB GLM-UCB

# Test single algorithm
python run_covertype_experiments.py --algorithms GLBOMD

# Compare new vs classic
python run_covertype_experiments.py --algorithms GLBOMD GLM-UCB
```

### More Trials for Better Statistics
```bash
# Run more trials for reliable results (takes longer)
python run_covertype_experiments.py --num-trials 20

# Quick test with fewer trials
python run_covertype_experiments.py --num-trials 3
```

## Algorithm Parameters

### Regularization Parameter (Kappa)
```bash
# Lower regularization
python run_covertype_experiments.py --kappa 100

# Higher regularization
python run_covertype_experiments.py --kappa 500

# Very low (for comparison)
python run_covertype_experiments.py --kappa 50
```

### Parameter Norm Bound (S)
```bash
# Different parameter norm bounds
python run_covertype_experiments.py --S 3
python run_covertype_experiments.py --S 10
python run_covertype_experiments.py --S 15
```

### Confidence Parameter (Delta)
```bash
# More conservative (lower confidence)
python run_covertype_experiments.py --delta 0.05

# More aggressive (higher confidence)
python run_covertype_experiments.py --delta 0.001
```

## Data Variations

### Custom Data Path
```bash
# Use different data file location
python run_covertype_experiments.py --data-path /path/to/your/covtype.data
```

### Different Random Seeds
```bash
# Different clustering/preprocessing
python run_covertype_experiments.py --random-state 42
python run_covertype_experiments.py --random-state 123
python run_covertype_experiments.py --random-state 999
```

## Output Control

### Custom Output Directory
```bash
# Save results to different location
python run_covertype_experiments.py --output-dir my_experiments/

# Organize by date
python run_covertype_experiments.py --output-dir Results/covertype_$(date +%Y%m%d)/
```

## Complete Experiment Examples

### Comprehensive Algorithm Comparison
```bash
# Full comparison with good statistics
python run_covertype_experiments.py \
  --num-trials 15 \
  -T 1500 \
  -K 80 \
  --target-class 2 \
  --num-features 15
```

### Quick Performance Screening
```bash
# Fast screening of algorithms
python run_covertype_experiments.py \
  --num-trials 3 \
  -T 200 \
  -K 20 \
  --algorithms GLBOMD OFUGLB RS-GLinUCB GLM-UCB
```

### Robustness Testing Across Classes
```bash
# Test on multiple target classes
for class in {1..7}; do
  python run_covertype_experiments.py \
    --target-class $class \
    --num-trials 5 \
    -T 800 \
    --output-dir Results/class_comparison/
done
```

### Feature Importance Study
```bash
# Test different numbers of features
for feat in 5 10 15 20; do
  python run_covertype_experiments.py \
    --num-features $feat \
    --num-trials 5 \
    -T 600 \
    --output-dir Results/feature_study/
done
```

## Understanding Output

The script generates several files for each experiment:

### Results Files
- `regret_T{T}_K{K}_class{class}_feat{feat}_trials{trials}.pkl`: Pickle file with regret data
- `time_T{T}_K{K}_class{class}_feat{feat}_trials{trials}.pkl`: Pickle file with timing data
- `metadata_T{T}_K{K}_class{class}_feat{feat}_trials{trials}.pkl`: Experiment metadata

### Plots
- `regret_T{T}_K{K}_class{class}_feat{feat}_trials{trials}.pdf`: Cumulative regret plot
- `time_T{T}_K{K}_class{class}_feat{feat}_trials{trials}.pdf`: Runtime comparison plot
- `combined_T{T}_K{K}_class{class}_feat{feat}_trials{trials}.pdf`: Combined regret vs. time plot

### Experiment Information
The script prints detailed information about:
- Dataset statistics (size, target class distribution)
- Clustering results (number of arms, expected rewards range)
- Algorithm parameters
- File locations for all outputs

## Tips for Efficient Experimentation

1. **Start Small**: Use small T, K, and few trials for initial testing
2. **Test Algorithms**: Run specific algorithms first before full comparison
3. **Incremental Scaling**: Gradually increase parameters for final experiments
4. **Parallel Runs**: The script uses parallel processing internally, but you can run multiple instances with different parameters
5. **Resource Monitoring**: Larger K and T values require more memory and time

## Example Workflow

```bash
# 1. Quick test to verify everything works
python run_covertype_experiments.py --num-trials 1 -T 50 -K 5

# 2. Test your target algorithms
python run_covertype_experiments.py --algorithms GLBOMD OFUGLB --num-trials 3 -T 200

# 3. Full experiment
python run_covertype_experiments.py --num-trials 10 -T 1000 -K 60

# 4. Extended analysis
python run_covertype_experiments.py --num-trials 20 -T 2000 -K 100 --num-features 20
```