import matplotlib.pyplot as plt
import numpy as np
import os
from typing import List, Dict

def generate_zipf_data(term_counts: Dict[str, int]) -> tuple[List[int], List[int]]:
    """
    Generates the rank and frequency lists required for Zipf's Law plots.
    
    Args:
        term_counts: A dictionary mapping term stems to their total frequency.
        
    Returns:
        A tuple: (ranks, frequencies), both sorted in descending order of frequency.
    """
    # 1. Get frequencies and sort in descending order (This implicitly assigns rank)
    frequencies = sorted(term_counts.values(), reverse=True)
    
    # 2. Create Ranks: 1, 2, 3, ... V (where V is vocabulary size)
    ranks = list(range(1, len(frequencies) + 1))
    
    return ranks, frequencies

def plot_zipf_linear(ranks: List[int], frequencies: List[int], title: str, filename: str, max_rank_to_show=1000):
    """
    Plots the Zipf's distribution on a linear scale, focusing on the extreme skew
    of the high-frequency terms (the "head" of the distribution).
    """
    if not ranks:
        print(f"No data to plot for {title}.")
        return

    # Restrict to the top N terms for visibility, as the full tail makes the plot unreadable
    ranks_show = ranks[:max_rank_to_show]
    frequencies_show = frequencies[:max_rank_to_show]

    plt.figure(figsize=(12, 7))
    
    plt.plot(ranks_show, frequencies_show, color='red', marker='o', linestyle='-', markersize=3, alpha=0.7)
    
    plt.title(f"{title} (Linear Scale - Top {max_rank_to_show:,} Terms)")
    plt.xlabel("Rank (r)")
    plt.ylabel("Frequency (f(r))")
    plt.grid(True, which="major", ls="--", lw=0.5)
    
    os.makedirs("data", exist_ok=True) 
    plt.savefig(f"data/{filename}_zipf_linear_plot.png")
    plt.close()
    print(f"✅ Saved {filename}_zipf_linear_plot.png")

def plot_zipf_loglog(ranks: List[int], frequencies: List[int], title: str, filename: str):
    """
    Plots the Zipf's Law distribution on a log-log scale.
    This plot must be generated to satisfy the assignment requirement of validating the power-law.
    """
    if not ranks:
        print(f"No data to plot for {title}.")
        return

    plt.figure(figsize=(12, 7))
    
    # 1. Plot Observed Data on a log-log scale
    plt.loglog(ranks, frequencies, marker='.', linestyle='None', alpha=0.6, label='Observed Term Frequency')
    
    # 2. Plot Theoretical Zipf's Law Line (f(r) = C / r)
    C = frequencies[0]
    theoretical_freqs = [C / r for r in ranks]
    plt.loglog(ranks, theoretical_freqs, 'r--', label=f'Theoretical Zipf ($\propto 1/r$)', alpha=0.8)

    plt.title(f"{title} (Log-Log Scale)")
    plt.xlabel("Rank (log r)")
    plt.ylabel("Frequency (log f(r))")
    plt.legend()
    plt.grid(True, which="both", ls="--", lw=0.5)
    
    os.makedirs("data", exist_ok=True) 
    plt.savefig(f"data/{filename}_zipf_loglog_plot.png")
    plt.close()
    print(f"✅ Saved {filename}_zipf_loglog_plot.png")


def plot_top_n_frequencies(term_counts: Dict[str, int], n: int, title: str, filename: str):
    """Plots the frequency of the Top N terms (standard bar chart)."""
    
    # Sort and take the top N
    sorted_terms = sorted(term_counts.items(), key=lambda item: item[1], reverse=True)
    top_n = sorted_terms[:n]
    terms = [item[0] for item in top_n]
    counts = [item[1] for item in top_n]
    
    plt.figure(figsize=(10, 5))
    plt.bar(terms, counts)
    plt.title(title)
    plt.xlabel("Term")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    os.makedirs("data", exist_ok=True) 
    plt.savefig(f"data/{filename}_freq_plot.png")
    plt.close()
    print(f"✅ Saved {filename}_freq_plot.png")

if __name__ == '__main__':
    print("This file contains utility functions and should be imported by main.py.")