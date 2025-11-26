# Real-Time-Ad-Optimization-Multi-Armed-Bandit-

A Python simulation comparing two strategies for ad selection: **Thompson Sampling (Multi-Armed Bandit)** and **Uniform Allocation (Standard A/B Test)**. This project demonstrates that Thompson Sampling achieves higher cumulative reward by intelligently balancing exploration and exploitation.

## Overview

This project simulates an online advertising scenario where we need to select which ad variant to show to maximize clicks. We compare:

1. **Thompson Sampling**: A Bayesian approach that uses Beta distributions to model click probabilities and naturally balances exploration vs exploitation
2. **Uniform Allocation**: Standard A/B testing approach that splits traffic equally across all variants

## Requirements

- Python 3.9+
- NumPy
- Matplotlib

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python ad_optimization.py
```

## Simulation Setup

- **5 Ad Variants** with true CTRs: [0.05, 0.07, 0.04, 0.08, 0.06]
- **10,000 impressions** per simulation
- Best performing ad is Ad 4 with 8% CTR (hidden from algorithms)

## Output

The script will:
1. Print simulation results including total clicks and traffic allocation
2. Generate a plot (`cumulative_reward_comparison.png`) comparing cumulative rewards

## Key Results

Thompson Sampling typically:
- Achieves ~25% more clicks than Uniform Allocation
- Allocates 60%+ of traffic to the best-performing ad
- Quickly learns to focus on high-performing variants while still exploring

## License

MIT License