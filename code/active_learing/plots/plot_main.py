"""
Developer: Alisa Kanganis 

This script plots the results of the active learning simulations used 
in the main paper. 
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# === Visual Style Constants ===
ITERATIONS = 20
BOTTOM_X_AXIS = "Batch number"
TOP_X_AXIS = "Acquired dataset size (%)"

AXES_FONT_SIZE = 20        # ← matched to plot_custom
LABEL_SIZE = 18            # ← matched to plot_custom
LINEWIDTH = 1.75
GRID_LINEWIDTH = 0.8
OPACITY = 0.25
BG_COLOR = "#eaeaf2"

# Finalized color palette
strategy_colors = {
    "Contrastive": "blue",
    "Entropy": "#FF8C00",
    "Full Supervision": "#4F4F4F",
    "Random": "#2ca02c",
    "Fourgram": "#9467bd",
    "Trigram": "#d62728"
}

# STANCE, ROBERTA, 75/25 SPLIT, 50/1000 BATCHES
def plot_sim1(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(12, 8))
    # ax1.set_facecolor(BG_COLOR)

    for name, data in strategy_data.items():
        x = data['Iteration'].values
        y = data['Mean'].values
        yerr = data['Std'].values
        color = strategy_colors.get(name, "black")

        ax1.plot(x, y, label=name, color=color,
                 linewidth=LINEWIDTH,
                 linestyle='--' if name == "Full Supervision" else '-')
        ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)

    sample_strategy = next(iter(strategy_data.values()))
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)
    xticks_filtered = xticks[1::2]

    ax1.set_xticks(xticks_filtered)
    ax1.set_xticklabels(x_labels[1::2], fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("F1", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    if "Full Supervision" in strategy_data:
        full_sup_max = strategy_data["Full Supervision"]['Mean'].max()
        ax1.set_ylim(bottom=0.3, top=round(full_sup_max + 0.05, 2))

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks_filtered)
    ax2.set_xticklabels(top_labels[1::2], fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle=':', color='gray', alpha=0.6)

    plt.tight_layout()
    
    # Turn off auto-legend placement inside plot
    # Create custom labels and handles as before
    handles, labels = ax1.get_legend_handles_labels()

    label_map = {
        "Contrastive": "CAL",
        "Entropy": "Maximum Entropy",
        "Fourgram": "Fourgram",
        "Trigram": "Trigram",
        "Random": "Random",
        "Full Supervision": "Full Supervision"
    }
    desired_order = ["Contrastive", "Entropy", "Fourgram", "Trigram", "Random", "Full Supervision"]
    label_to_handle = dict(zip(labels, handles))
    ordered_handles = [label_to_handle[l] for l in desired_order if l in label_to_handle]
    ordered_labels = [label_map[l] for l in desired_order if l in label_to_handle]
        
    # ax1.legend(
    #     handles=ordered_handles,
    #     labels=ordered_labels,
    #     loc='lower left',
    #     bbox_to_anchor=(1.02, 0.0),
    #     fontsize=LABEL_SIZE,
    #     frameon=True
    # )

    ax1.legend(
        handles=ordered_handles,
        labels=ordered_labels,
        loc='lower right',
        fontsize=LABEL_SIZE,
        frameon=True
    )

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()
    

# STANCE, ROBERTA, 90/10 SPLIT, 50/1000 BATCHES
def plot_sim2(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(12, 8))
    # ax1.set_facecolor(BG_COLOR)

    for name, data in strategy_data.items():
        x = data['Iteration'].values
        y = data['Mean'].values
        yerr = data['Std'].values
        color = strategy_colors.get(name, "black")

        ax1.plot(x, y, label=name, color=color,
                 linewidth=LINEWIDTH,
                 linestyle='--' if name == "Full Supervision" else '-')
        ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)

    sample_strategy = next(iter(strategy_data.values()))
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)
    xticks_filtered = xticks[1::2]

    ax1.set_xticks(xticks_filtered)
    ax1.set_xticklabels(x_labels[1::2], fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("F1", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    if "Full Supervision" in strategy_data:
        full_sup_max = strategy_data["Full Supervision"]['Mean'].max()
        ax1.set_ylim(bottom=0.4, top=round(full_sup_max + 0.05, 2))

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks_filtered)
    ax2.set_xticklabels(top_labels[1::2], fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle='solid', color='white', alpha=1.0)

    plt.tight_layout()
    
    # Create legend matching plot_sim1
    handles, labels = ax1.get_legend_handles_labels()

    label_map = {
        "Contrastive": "CAL",
        "Entropy": "Maximum Entropy",
        "Fourgram": "Fourgram",
        "Trigram": "Trigram",
        "Random": "Random",
        "Full Supervision": "Full Supervision"
    }
    desired_order = ["Contrastive", "Entropy", "Fourgram", "Trigram", "Random", "Full Supervision"]
    label_to_handle = dict(zip(labels, handles))
    ordered_handles = [label_to_handle[l] for l in desired_order if l in label_to_handle]
    ordered_labels = [label_map[l] for l in desired_order if l in label_to_handle]

    # ax1.legend(
    #     handles=ordered_handles,
    #     labels=ordered_labels,
    #     loc='lower left',
    #     bbox_to_anchor=(1.02, 0.0),
    #     fontsize=LABEL_SIZE,
    #     frameon=True
    # )
    
    ax1.legend(
        handles=ordered_handles,
        labels=ordered_labels,
        loc='lower right',
        fontsize=LABEL_SIZE,
        frameon=True
    )

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()


# STANCE, MODERN, 75/25 SPLIT, 50/1000 BATCHES
def plot_sim3(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    # ax1.set_facecolor(BG_COLOR)

    for name, data in strategy_data.items():
        x = data['Iteration'].values
        y = data['Mean'].values
        yerr = data['Std'].values
        color = strategy_colors.get(name, "black")

        ax1.plot(x, y, label=name, color=color,
                 linewidth=LINEWIDTH,
                 linestyle='--' if name == "Full Supervision" else '-')
        ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)

    sample_strategy = next(iter(strategy_data.values()))
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)
    xticks_filtered = xticks[1::2]

    ax1.set_xticks(xticks_filtered)
    ax1.set_xticklabels(x_labels[1::2], fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("F1", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    if "Full Supervision" in strategy_data:
        full_sup_max = strategy_data["Full Supervision"]['Mean'].max()
        ax1.set_ylim(bottom=0.8, top=round(full_sup_max + 0.01, 2))

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks_filtered)
    ax2.set_xticklabels(top_labels[1::2], fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle=':', color='gray', alpha=0.6)

    plt.tight_layout()
    
        # Create legend matching plot_sim1
    handles, labels = ax1.get_legend_handles_labels()

    label_map = {
        "Contrastive": "CAL",
        "Entropy": "Maximum Entropy",
        "Fourgram": "Fourgram",
        "Trigram": "Trigram",
        "Random": "Random",
        "Full Supervision": "Full Supervision"
    }
    desired_order = ["Contrastive", "Entropy", "Fourgram", "Trigram", "Random", "Full Supervision"]
    label_to_handle = dict(zip(labels, handles))
    ordered_handles = [label_to_handle[l] for l in desired_order if l in label_to_handle]
    ordered_labels = [label_map[l] for l in desired_order if l in label_to_handle]

    # ax1.legend(
    #     handles=ordered_handles,
    #     labels=ordered_labels,
    #     loc='lower left',
    #     bbox_to_anchor=(1.02, 0.0),
    #     fontsize=LABEL_SIZE,
    #     frameon=True
    # )
    
    ax1.legend(
        handles=ordered_handles,
        labels=ordered_labels,
        loc='lower right',
        fontsize=LABEL_SIZE,
        frameon=True
    )

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()


# TDW, ROBERTA, 75/25 SPLIT, 50/1000 BATCHES
def plot_sim4(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(12, 8))
    # ax1.set_facecolor(BG_COLOR)

    for name, data in strategy_data.items():
        x = data['Iteration'].values
        y = data['Mean'].values
        yerr = data['Std'].values
        color = strategy_colors.get(name, "black")

        ax1.plot(x, y, label=name, color=color,
                 linewidth=LINEWIDTH,
                 linestyle='--' if name == "Full Supervision" else '-')
        ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)

    sample_strategy = next(iter(strategy_data.values()))
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)
    xticks_filtered = xticks[1::2]

    ax1.set_xticks(xticks_filtered)
    ax1.set_xticklabels(x_labels[1::2], fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("F1", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    if "Full Supervision" in strategy_data:
        full_sup_max = strategy_data["Full Supervision"]['Mean'].max()
        ax1.set_ylim(bottom=0.325, top=round(full_sup_max + 0.025, 2))
        ax1.set_yticks(np.arange(0.35, round(full_sup_max + 0.025, 2), 0.10))

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks_filtered)
    ax2.set_xticklabels(top_labels[1::2], fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle=':', color='gray', alpha=0.6)

    plt.tight_layout()
    
        # Create legend matching plot_sim1
    handles, labels = ax1.get_legend_handles_labels()

    label_map = {
        "Contrastive": "CAL",
        "Entropy": "Maximum Entropy",
        "Fourgram": "Fourgram",
        "Trigram": "Trigram",
        "Random": "Random",
        "Full Supervision": "Full Supervision"
    }
    desired_order = ["Contrastive", "Entropy", "Fourgram", "Trigram", "Random", "Full Supervision"]
    label_to_handle = dict(zip(labels, handles))
    ordered_handles = [label_to_handle[l] for l in desired_order if l in label_to_handle]
    ordered_labels = [label_map[l] for l in desired_order if l in label_to_handle]

    # ax1.legend(
    #     handles=ordered_handles,
    #     labels=ordered_labels,
    #     loc='lower left',
    #     bbox_to_anchor=(1.02, 0.0),
    #     fontsize=LABEL_SIZE,
    #     frameon=True
    # )
    
    ax1.legend(
        handles=ordered_handles,
        labels=ordered_labels,
        loc='lower right',
        fontsize=LABEL_SIZE,
        frameon=True
    )

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()
    

# STANCE, ROBERTA, 75/25 SPLIT, 150/1050 BATCHES
def plot_sim5(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(12, 8))
    # ax1.set_facecolor(BG_COLOR)

    for name, data in strategy_data.items():
        x = data['Iteration'].values
        y = data['Mean'].values
        yerr = data['Std'].values
        color = strategy_colors.get(name, "black")

        ax1.plot(x, y, label=name, color=color,
                 linewidth=LINEWIDTH,
                 linestyle='--' if name == "Full Supervision" else '-')
        ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)

    sample_strategy = next(iter(strategy_data.values()))
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)

    # Show ALL tick labels
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(x_labels, fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("F1", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.3f}"))
    if "Full Supervision" in strategy_data:
        full_sup_max = strategy_data["Full Supervision"]['Mean'].max()
        ax1.set_ylim(bottom=0.98, top=round(full_sup_max + 0.005, 2))

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(top_labels, fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle=':', color='gray', alpha=0.6)

    plt.tight_layout()
    
        # Create legend matching plot_sim1
    handles, labels = ax1.get_legend_handles_labels()

    label_map = {
        "Contrastive": "CAL",
        "Entropy": "Maximum Entropy",
        "Fourgram": "Fourgram",
        "Trigram": "Trigram",
        "Random": "Random",
        "Full Supervision": "Full Supervision"
    }
    desired_order = ["Contrastive", "Entropy", "Fourgram", "Trigram", "Random", "Full Supervision"]
    label_to_handle = dict(zip(labels, handles))
    ordered_handles = [label_to_handle[l] for l in desired_order if l in label_to_handle]
    ordered_labels = [label_map[l] for l in desired_order if l in label_to_handle]

    # ax1.legend(
    #     handles=ordered_handles,
    #     labels=ordered_labels,
    #     loc='lower left',
    #     bbox_to_anchor=(1.02, 0.0),
    #     fontsize=LABEL_SIZE,
    #     frameon=True
    # )

    ax1.legend(
        handles=ordered_handles,
        labels=ordered_labels,
        loc='lower right',
        fontsize=LABEL_SIZE,
        frameon=True
    )

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()
    

# STANCE, MODERN, 75/25 SPLIT, 150/1050 BATCHES
def plot_sim6(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(12, 8))
    # ax1.set_facecolor(BG_COLOR)

    plotted_names = []

    for name in ["Contrastive", "Entropy", "Full Supervision"]:
        if name in strategy_data:
            data = strategy_data[name]
            x = data['Iteration'].values
            y = data['Mean'].values
            yerr = data['Std'].values
            color = strategy_colors.get(name, "black")

            ax1.plot(x, y, label=name, color=color,
                     linewidth=LINEWIDTH,
                     linestyle='--' if name == "Full Supervision" else '-')
            ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)
            plotted_names.append(name)

    if not plotted_names:
        print("❌ No valid strategies to plot.")
        return

    sample_strategy = strategy_data[plotted_names[0]]
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)

    ax1.set_xticks(xticks)
    ax1.set_xticklabels(x_labels, fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("F1", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.2f}"))
    if "Full Supervision" in strategy_data:
        full_sup_max = strategy_data["Full Supervision"]['Mean'].max()
        ax1.set_ylim(bottom=0.94, top=round(full_sup_max + 0.005, 2))

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(top_labels, fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle=':', color='gray', alpha=0.6)

    plt.tight_layout()

        # Create legend matching plot_sim1
    handles, labels = ax1.get_legend_handles_labels()

    label_map = {
        "Contrastive": "CAL",
        "Entropy": "Maximum Entropy",
        "Full Supervision": "Full Supervision"
    }
    desired_order = ["Contrastive", "Entropy", "Full Supervision"]
    label_to_handle = dict(zip(labels, handles))
    ordered_handles = [label_to_handle[l] for l in desired_order if l in label_to_handle]
    ordered_labels = [label_map[l] for l in desired_order if l in label_to_handle]

    # ax1.legend(
    #     handles=ordered_handles,
    #     labels=ordered_labels,
    #     loc='lower left',
    #     bbox_to_anchor=(1.02, 0.0),
    #     fontsize=LABEL_SIZE,
    #     frameon=True
    # )
    
    ax1.legend(
        handles=ordered_handles,
        labels=ordered_labels,
        loc='lower right',
        fontsize=LABEL_SIZE,
        frameon=True
    )

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()


# BINARY
def plot_sim7(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(12, 8))
    # ax1.set_facecolor(BG_COLOR)

    for name, data in strategy_data.items():
        x = data['Iteration'].values
        y = data['Mean'].values
        yerr = data['Std'].values
        color = strategy_colors.get(name, "black")

        ax1.plot(x, y, label=name, color=color,
                 linewidth=LINEWIDTH,
                 linestyle='--' if name == "Full Supervision" else '-')
        ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)

    sample_strategy = next(iter(strategy_data.values()))
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)

    # Show ALL tick labels
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(x_labels, fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("F1", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.3f}"))
    if "Full Supervision" in strategy_data:
        full_sup_max = strategy_data["Full Supervision"]['Mean'].max()
        ax1.set_ylim(bottom=0.9, top=round(full_sup_max + 0.005, 2))

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(top_labels, fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle=':', color='gray', alpha=0.6)

    plt.tight_layout()

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()


def plot_np_stdev(csv_path, output_path, title="Querying Strategies - F1 Macro over Iterations"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(csv_path).dropna(axis=1, how='all')

    strategy_start_indices = df[df.iloc[:, 0].notna()].index.tolist()
    strategy_names = df.iloc[strategy_start_indices, 0].tolist()
    strategy_start_indices.append(len(df))

    strategy_data = {}

    for i, name in enumerate(strategy_names):
        start_idx = strategy_start_indices[i] + 1
        end_idx = strategy_start_indices[i + 1]
        block = df.iloc[start_idx:end_idx].copy()
        block = block.drop(columns=[col for col in block.columns if 'Unnamed' in col])
        block = block.dropna(subset=['Iteration', '% Dataset Acquired'])

        block['Iteration'] = pd.to_numeric(block['Iteration'], errors='coerce')
        block['% Dataset Acquired'] = block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            block[run_col] = pd.to_numeric(block[run_col], errors='coerce')

        block['Mean'] = block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        block['Std'] = block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        block = block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        name_clean = name.strip().lower()
        if name_clean == "passive":
            name = "Full Supervision"
        elif name_clean == "random":
            name = "Random"

        strategy_data[name] = block

    # Pre-header contrastive block
    if strategy_start_indices[0] > 0:
        contrastive_block = df.iloc[:strategy_start_indices[0]].copy()
        contrastive_block = contrastive_block.drop(columns=[col for col in contrastive_block.columns if 'Unnamed' in col])
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired'])

        contrastive_block['Iteration'] = pd.to_numeric(contrastive_block['Iteration'], errors='coerce')
        contrastive_block['% Dataset Acquired'] = contrastive_block['% Dataset Acquired'].str.replace('%', '').astype(float)

        for run_col in [f'Run {i}' for i in range(1, 6)]:
            contrastive_block[run_col] = pd.to_numeric(contrastive_block[run_col], errors='coerce')

        contrastive_block['Mean'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].mean(axis=1)
        contrastive_block['Std'] = contrastive_block[[f'Run {i}' for i in range(1, 6)]].std(axis=1)
        contrastive_block = contrastive_block.dropna(subset=['Iteration', '% Dataset Acquired', 'Mean', 'Std'])

        strategy_data['Contrastive'] = contrastive_block

    # === Filter to Iteration 2–7 ===
    for name in strategy_data:
        strategy_data[name] = strategy_data[name][strategy_data[name]['Iteration'].between(2, 7)].reset_index(drop=True)

    # === Plotting ===
    fig, ax1 = plt.subplots(figsize=(9, 7))

    for name in ['Contrastive', 'Entropy']:
        if name not in strategy_data:
            continue
        data = strategy_data[name]
        x = data['Iteration'].values
        y = data['Mean'].values
        yerr = data['Std'].values
        color = strategy_colors.get(name, "black")

        ax1.plot(x, y, label=name, color=color,
                 linewidth=LINEWIDTH,
                 linestyle='--' if name == "Full Supervision" else '-')
        ax1.fill_between(x, y - yerr, y + yerr, color=color, alpha=OPACITY)

    # Horizontal reference line (with legend label)
    random_baseline_line = ax1.axhline(
        0.25, color='#4F4F4F', linestyle='--', linewidth=2,
        #label="Expected Proportion from Uniform Random Sampling the Unlabeled Pool (n=150)"
        label="Unif. Random Samp."
    )

    sample_strategy = next(iter(strategy_data.values()))
    xticks = sample_strategy['Iteration'].values
    x_labels = xticks.astype(int)

    ax1.set_xticks(xticks)
    ax1.set_xticklabels(x_labels, fontsize=LABEL_SIZE)
    ax1.set_xlim(min(xticks), max(xticks))
    ax1.set_xlabel(BOTTOM_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    #ax1.set_ylabel("Stance-Positive Instances (%)", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.set_ylabel("Opinion-Positive Instances (%)", fontsize=AXES_FONT_SIZE, labelpad=15)
    ax1.tick_params(axis='both', labelsize=LABEL_SIZE)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1f}"))

    ax1.set_ylim(0.1, 0.8)
    ax1.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())
    top_labels = [f"{int(p)}%" for p in sample_strategy['% Dataset Acquired']]
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(top_labels, fontsize=LABEL_SIZE)
    ax2.set_xlabel(TOP_X_AXIS, fontsize=AXES_FONT_SIZE, labelpad=15)
    ax2.tick_params(axis='x', labelsize=LABEL_SIZE)

    ax1.grid(True, which='both', axis='both', linestyle=':', color='gray', alpha=0.6)

    plt.tight_layout()

    # Legend
    handles, labels = ax1.get_legend_handles_labels()
    label_map = {
        "Contrastive": "CAL",
        "Entropy": "Maximum Entropy",
        #"Expected Proportion from Uniform Random Sampling the Unlabeled Pool (n=150)":
        #    "Expected Proportion from Uniform \nRandom Sampling the Unlabeled Pool (n=150)"
        "Unif. Random Samp.": "Unif. Random Samp."
    }
    desired_order = [
        "Contrastive",
        "Entropy",
        #"Expected Proportion from Uniform Random Sampling the Unlabeled Pool (n=150)"
        "Unif. Random Samp."
    ]

    label_to_handle = dict(zip(labels, handles))
    ordered_handles = [label_to_handle[l] for l in desired_order if l in label_to_handle]
    ordered_labels = [label_map[l] for l in desired_order if l in label_to_handle]


    ax_fontsize = LABEL_SIZE - 2
    ax1.legend(
        handles=ordered_handles,
        labels=ordered_labels,
        loc='upper right',
        fontsize=ax_fontsize,
        frameon=True
    )

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved as: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")

    plt.show()
    

plot_name = "pos_stdev"
plot_np_stdev(
    csv_path="./sheets/pos_stdev.csv",
    #output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
    output_path=f"./{plot_name}.png",
    title="(Stance, RoBERTa, 75/25 Split, 150/1050 Batches)"
)

# plot_name = "pos_stdev_rob"
# plot_np_stdev(
#     csv_path="/shared/25abk2/thesis/plots/sheets/pos_stdev_rob.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, RoBERTa, 75/25 Split, 150/1050 Batches)"
# )

# plot_name = "all_stance_150_modern_7525"
# plot_sim5(
#     csv_path="/shared/25abk2/thesis/plots/sheets/all_stance_150_modern_7525.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, RoBERTa, 75/25 Split, 150/1050 Batches)"
# )

# exit()
# # === Example Usage ===
# plot_name = "stance_50_roberta_7525"
# plot_sim1(
#     csv_path="/shared/25abk2/thesis/plots/sheets/stance_50_roberta_7525.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, RoBERTa, 75/25 Split, 50/1000 Batches)"
# )

# plot_name = "stance_50_roberta_9010"
# plot_sim2(
#     csv_path="/shared/25abk2/thesis/plots/sheets/stance_50_roberta_9010.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, RoBERTa, 90/10 Split, 50/1000 Batches)"
# )

# plot_name = "stance_50_modern_7525"
# plot_sim3(
#     csv_path="/shared/25abk2/thesis/plots/sheets/stance_50_modern_7525.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, modernBERT, 75/25 Split, 50/1000 Batches)"
# )

# plot_name = "tdw_50_roberta_7525"
# plot_sim4(
#     csv_path="/shared/25abk2/thesis/plots/sheets/tdw_50_roberta_7525.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(TDW, RoBERTa, 75/25 Split, 50/1000 Batches)"
# )

# plot_name = "stance_150_roberta_7525"
# plot_sim5(
#     csv_path="/shared/25abk2/thesis/plots/sheets/stance_150_roberta_7525.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, RoBERTa, 75/25 Split, 150/1050 Batches)"
# )

# plot_name = "binary_f1"
# plot_sim7(
#     csv_path="/shared/25abk2/thesis/plots/sheets/binary_f1.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, RoBERTa, 75/25 Split, 150/1050 Batches)"
# )

# plot_name = "stance_150_modern_7525"
# plot_sim6(
#     csv_path="/shared/25abk2/thesis/plots/sheets/stance_150_modern_7525.csv",
#     output_path=f"/shared/25abk2/thesis/plots/saved_plots_v2/{plot_name}.png",
#     title="(Stance, modernBERT, 75/25 Split, 150/1050 Batches)"
# )