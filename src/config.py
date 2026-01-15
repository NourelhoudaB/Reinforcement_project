"""
Configuration file for RL Platformer Project
"""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models', 'saved_models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
LOGS_DIR = os.path.join(RESULTS_DIR, 'logs')

# Create directories if they don't exist
for directory in [MODELS_DIR, PLOTS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Environment configuration
ENV_CONFIG = {
    'grid_size': 10,
    'max_steps': 200,
    'render_fps': 60,
}

# Training configuration
TRAINING_CONFIG = {
    'num_episodes': 500,
    'eval_episodes': 100,
    'save_frequency': 50,
    'verbose': True,
}

# Algorithm hyperparameters
HYPERPARAMS = {
    'Q-Learning': {
        'alpha': 0.1,        # Learning rate
        'gamma': 0.95,       # Discount factor
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
    },
    'SARSA': {
        'alpha': 0.1,
        'gamma': 0.95,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
    },
    'Monte Carlo': {
        'gamma': 0.95,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
    },
    'DQN': {
        'learning_rate': 0.001,
        'gamma': 0.95,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'batch_size': 64,
        'memory_size': 10000,
        'target_update': 10,
        'hidden_size': 128,
    }
}

# Visualization settings
VIZ_CONFIG = {
    'cell_size': 60,
    'colors': {
        'background': (30, 30, 40),
        'grid': (50, 50, 60),
        'agent': (52, 152, 219),
        'goal': (46, 204, 113),
        'obstacle': (231, 76, 60),
        'coin': (241, 196, 15),
        'text': (255, 255, 255),
    },
    'font_size': 24,
}

# Plotting style
PLOT_STYLE = {
    'figure_size': (15, 10),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid',
    'colors': {
        'Q-Learning': '#3b82f6',
        'SARSA': '#10b981',
        'Monte Carlo': '#f59e0b',
        'DQN': '#8b5cf6',
    }
}