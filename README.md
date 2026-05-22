# BiFE: Bi-Fidelity Evolutionary Optimization for Branching Policy Discovery

This repository contains the code for **BiFE**, a bi-fidelity evolutionary optimization framework for automated discovery of branching policies in branch-and-bound solvers.

## Attribution

This codebase builds upon the [LLM4AD](https://github.com/Optima-CityU/LLM4AD) (Large Language Models for Algorithm Discovery) framework. We gratefully acknowledge the LLM4AD authors for providing a solid foundation for LLM-driven algorithm discovery.

## Project Structure

```
.
├── code_generation.py          # Extract best discovered policies from logs
├── evaluate_branching_ecole.py # Evaluate branching policies using Ecole environment
├── evaluate_branching_print.py # Print and analyze evaluation results
├── get_samples_parallel.py     # Parallel collection of training samples
├── run_bife_branching.py        # Main entry point for running BiFE
├── README.md                     # This file
└── llm4ad/                     # Core framework (adapted from LLM4AD)
    ├── base/                   # Base classes for LLM, evaluation, etc.
    ├── method/
    │   └── bife/               # BiFE method implementation
    ├── task/
    │   └── optimization/
    │       └── branching/      # Branching task definition and evaluation
    └── tools/                  # Utilities (LLM API, profiler, etc.)
```

## Usage

```bash
# Step 1: Collect training samples via strong branching
python get_samples_parallel.py --samples_dir ./samples/SC --instances_dir /path/to/instances --data_max_samples 1000

# Step 2: Run BiFE with bi-fidelity evaluation
python run_bife_branching.py --use_bifidelity --samples_path ./samples/SC --instances_path /path/to/instances --logs_path logs_branching

# Or run without bi-fidelity (standard EoH)
python run_bife_branching.py --samples_path ./samples/SC --instances_path /path/to/instances --logs_path logs_branching
```

## Requirements

- Python 3.8+
- PySCIPOpt
- Ecole
- NumPy, SciPy, PyTorch
