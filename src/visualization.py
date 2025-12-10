import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import os

def plot_convergence(history_dict, save_path='joa_convergence_plots.png'):
    """
    Plots convergence curves for JOA optimization (Fitness vs Iterations).
    Similar to Figure 9 in PDF.
    
    Args:
        history_dict: Dictionary {model_name: list_of_fitness_values}
    """
    plt.figure(figsize=(10, 6))
    
    for model_name, history in history_dict.items():
        plt.plot(history, label=f'{model_name} (Best Fitness)')
        
    plt.title('JOA Convergence Feature Selection')
    plt.xlabel('Iterations')
    plt.ylabel('Cost (1 - Accuracy)')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    print(f"Convergence plot saved to {save_path}")
    plt.close()

def plot_performance_comparison(results_df, save_path='performance_comparison.png'):
    """
    Plots bar charts comparing models with and without JOA.
    Similar to Figures 7 & 8 in PDF.
    """
    # Reshape dataframe for plotting
    # Columns: Model, Method (Baseline/JOA), Accuracy, Sensitivity, Specificity, AUC
    
    metrics = ['Accuracy', 'Sensitivity', 'Specificity', 'AUC']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        sns.barplot(data=results_df, x='Model', y=metric, hue='Method', ax=axes[i])
        axes[i].set_title(f'{metric} Comparison')
        axes[i].set_ylim(0, 1.05)
        for container in axes[i].containers:
            axes[i].bar_label(container, fmt='%.2f')
            
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Performance comparison plot saved to {save_path}")
    plt.close()
