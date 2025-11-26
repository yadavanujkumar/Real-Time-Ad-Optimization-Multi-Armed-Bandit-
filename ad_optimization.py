"""
Ad Optimization Simulation: Thompson Sampling vs Uniform Allocation

This script compares two strategies for ad selection:
1. Thompson Sampling (Multi-Armed Bandit approach)
2. Uniform Allocation (Standard A/B Test)

The goal is to demonstrate that Thompson Sampling achieves higher cumulative
reward by intelligently balancing exploration and exploitation.

Author: Data Scientist
Python Version: 3.9+
Required Libraries: NumPy, Matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# Configuration
# =============================================================================

# Number of ad variants (arms)
N_ARMS = 5

# True Click-Through Rates (CTRs) for each ad variant
# These are hidden from the algorithms and only used to simulate clicks
TRUE_CTRS = np.array([0.05, 0.07, 0.04, 0.08, 0.06])

# Total number of impressions (trials) to simulate
N_IMPRESSIONS = 10000

# Random seed for reproducibility
RANDOM_SEED = 42


# =============================================================================
# Thompson Sampling Implementation
# =============================================================================

def thompson_sampling(n_arms, n_impressions, true_ctrs, rng):
    """
    Implement Thompson Sampling for ad selection.
    
    Thompson Sampling uses a Beta distribution to model the probability of 
    success (click) for each ad. It samples from these distributions to 
    select which ad to show, naturally balancing exploration and exploitation.
    
    Parameters:
    -----------
    n_arms : int
        Number of ad variants
    n_impressions : int
        Total number of impressions to simulate
    true_ctrs : np.array
        True click-through rates for each arm (used to simulate clicks)
    rng : np.random.Generator
        Random number generator for reproducibility
    
    Returns:
    --------
    cumulative_rewards : np.array
        Cumulative clicks at each time step
    arm_selections : np.array
        Count of how many times each arm was selected
    """
    # Initialize Beta distribution parameters for each arm
    # Alpha = successes (clicks) + 1, Beta = failures (no clicks) + 1
    # Starting with uninformative priors: Alpha=1, Beta=1
    alpha = np.ones(n_arms)  # Successes + 1
    beta = np.ones(n_arms)   # Failures + 1
    
    # Track metrics
    cumulative_rewards = np.zeros(n_impressions)
    arm_selections = np.zeros(n_arms)
    total_clicks = 0
    
    for t in range(n_impressions):
        # Sample from Beta distribution for each arm
        samples = rng.beta(alpha, beta)
        
        # Select the arm with highest sampled value
        chosen_arm = np.argmax(samples)
        arm_selections[chosen_arm] += 1
        
        # Simulate the click (reward) based on true CTR
        click = rng.random() < true_ctrs[chosen_arm]
        
        # Update Beta distribution parameters for chosen arm
        if click:
            alpha[chosen_arm] += 1
            total_clicks += 1
        else:
            beta[chosen_arm] += 1
        
        # Track cumulative reward
        cumulative_rewards[t] = total_clicks
    
    return cumulative_rewards, arm_selections


# =============================================================================
# Uniform Allocation (A/B Test) Implementation
# =============================================================================

def uniform_allocation(n_arms, n_impressions, true_ctrs, rng):
    """
    Implement Uniform Allocation (Standard A/B Test) for ad selection.
    
    This approach splits traffic evenly across all ad variants,
    giving each variant an equal share of impressions (20% each for 5 arms).
    
    Parameters:
    -----------
    n_arms : int
        Number of ad variants
    n_impressions : int
        Total number of impressions to simulate
    true_ctrs : np.array
        True click-through rates for each arm (used to simulate clicks)
    rng : np.random.Generator
        Random number generator for reproducibility
    
    Returns:
    --------
    cumulative_rewards : np.array
        Cumulative clicks at each time step
    arm_selections : np.array
        Count of how many times each arm was selected
    """
    # Pre-generate all arm selections for efficiency
    all_arm_choices = rng.choice(n_arms, size=n_impressions)
    
    # Pre-generate all random values for click simulation
    random_values = rng.random(n_impressions)
    
    # Track metrics
    arm_selections = np.zeros(n_arms)
    total_clicks = 0
    rewards = np.zeros(n_impressions)
    
    for t in range(n_impressions):
        chosen_arm = all_arm_choices[t]
        arm_selections[chosen_arm] += 1
        
        # Simulate the click (reward) based on true CTR
        if random_values[t] < true_ctrs[chosen_arm]:
            total_clicks += 1
        
        rewards[t] = total_clicks
    
    return rewards, arm_selections


# =============================================================================
# Main Simulation and Visualization
# =============================================================================

def run_simulation():
    """
    Run the complete simulation comparing Thompson Sampling and Uniform Allocation.
    """
    # Set different random seeds for reproducibility and fair comparison
    # Each algorithm gets its own independent random stream
    rng_ts = np.random.default_rng(RANDOM_SEED)
    rng_ab = np.random.default_rng(RANDOM_SEED + 1)
    
    print("=" * 60)
    print("Ad Optimization Simulation: Thompson Sampling vs A/B Test")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  - Number of Ad Variants: {N_ARMS}")
    print(f"  - True CTRs: {TRUE_CTRS.tolist()}")
    print(f"  - Best Arm: Ad {np.argmax(TRUE_CTRS) + 1} (CTR: {np.max(TRUE_CTRS):.2%})")
    print(f"  - Total Impressions: {N_IMPRESSIONS:,}")
    print()
    
    # Run Thompson Sampling
    print("Running Thompson Sampling simulation...")
    ts_rewards, ts_selections = thompson_sampling(
        N_ARMS, N_IMPRESSIONS, TRUE_CTRS, rng_ts
    )
    
    # Run Uniform Allocation (A/B Test)
    print("Running Uniform Allocation (A/B Test) simulation...")
    ab_rewards, ab_selections = uniform_allocation(
        N_ARMS, N_IMPRESSIONS, TRUE_CTRS, rng_ab
    )
    
    # ==========================================================================
    # Print Results
    # ==========================================================================
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    # Final clicks
    ts_total_clicks = int(ts_rewards[-1])
    ab_total_clicks = int(ab_rewards[-1])
    
    print(f"\nTotal Clicks:")
    print(f"  - Thompson Sampling: {ts_total_clicks:,} clicks")
    print(f"  - Uniform Allocation: {ab_total_clicks:,} clicks")
    print(f"  - Improvement: {ts_total_clicks - ab_total_clicks:,} more clicks "
          f"({(ts_total_clicks - ab_total_clicks) / ab_total_clicks * 100:.1f}%)")
    
    # Traffic allocation for Thompson Sampling
    best_arm_idx = np.argmax(TRUE_CTRS)
    ts_best_arm_traffic = ts_selections[best_arm_idx] / N_IMPRESSIONS * 100
    
    print(f"\nTraffic Allocation (Thompson Sampling):")
    for i in range(N_ARMS):
        percentage = ts_selections[i] / N_IMPRESSIONS * 100
        marker = " (Best)" if i == best_arm_idx else ""
        print(f"  - Ad {i + 1}: {percentage:.1f}%{marker}")
    
    print(f"\nBest Arm Traffic Allocation:")
    print(f"  - Thompson Sampling allocated {ts_best_arm_traffic:.1f}% of traffic "
          f"to the best arm (Ad {best_arm_idx + 1})")
    print(f"  - Uniform Allocation allocates {100/N_ARMS:.1f}% to each arm")
    
    # ==========================================================================
    # Plot Results
    # ==========================================================================
    
    plt.figure(figsize=(12, 6))
    
    # Plot cumulative rewards
    impressions = np.arange(1, N_IMPRESSIONS + 1)
    plt.plot(impressions, ts_rewards, label='Thompson Sampling (MAB)', 
             color='#2ecc71', linewidth=2)
    plt.plot(impressions, ab_rewards, label='Uniform Allocation (A/B Test)', 
             color='#e74c3c', linewidth=2, linestyle='--')
    
    # Formatting
    plt.xlabel('Number of Impressions', fontsize=12)
    plt.ylabel('Cumulative Clicks (Total Reward)', fontsize=12)
    plt.title('Cumulative Reward Comparison:\nThompson Sampling vs Uniform Allocation', 
              fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Add annotation with final results
    plt.annotate(f'TS: {ts_total_clicks:,} clicks', 
                 xy=(N_IMPRESSIONS, ts_rewards[-1]),
                 xytext=(N_IMPRESSIONS * 0.85, ts_rewards[-1] + 30),
                 fontsize=10, color='#2ecc71',
                 arrowprops=dict(arrowstyle='->', color='#2ecc71', lw=1.5))
    plt.annotate(f'A/B: {ab_total_clicks:,} clicks', 
                 xy=(N_IMPRESSIONS, ab_rewards[-1]),
                 xytext=(N_IMPRESSIONS * 0.85, ab_rewards[-1] - 50),
                 fontsize=10, color='#e74c3c',
                 arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5))
    
    plt.tight_layout()
    plt.savefig('cumulative_reward_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nPlot saved as 'cumulative_reward_comparison.png'")
    print("=" * 60)


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    run_simulation()
