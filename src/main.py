"""
Main script for training and visualizing RL agents
"""

import argparse
import os
from datetime import datetime

# Import project modules
from src.environment.platformer import PlatformerEnv
from src.agents.q_learning import QLearningAgent
from src.agents.sarsa import SARSAAgent
from src.agents.monte_carlo import MonteCarloAgent
from src.training.trainer import Trainer, compare_algorithms
from src.visualization.game_renderer import visualize_agent
from src.visualization.analysis_plots import RLAnalyzer
from src.config import *


def train_single_agent(algorithm: str, num_episodes: int = 500, visualize: bool = True):
    """Train a single agent."""
    print(f"\n{'='*80}")
    print(f"Training {algorithm} Agent")
    print(f"{'='*80}\n")
    
    # Create environment
    env = PlatformerEnv(
        grid_size=ENV_CONFIG['grid_size'],
        max_steps=ENV_CONFIG['max_steps']
    )
    
    # Create agent
    if algorithm == 'Q-Learning':
        agent = QLearningAgent(
            actions=env.actions,
            **HYPERPARAMS['Q-Learning']
        )
    elif algorithm == 'SARSA':
        agent = SARSAAgent(
            actions=env.actions,
            **HYPERPARAMS['SARSA']
        )
    elif algorithm == 'Monte Carlo':
        agent = MonteCarloAgent(
            actions=env.actions,
            **HYPERPARAMS['Monte Carlo']
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    # Train
    trainer = Trainer(env, agent, verbose=TRAINING_CONFIG['verbose'])
    stats = trainer.train(num_episodes=num_episodes)
    
    # Evaluate
    print(f"\nEvaluating {algorithm}...")
    eval_stats = trainer.evaluate(num_episodes=TRAINING_CONFIG['eval_episodes'])
    
    print(f"\n{algorithm} Training Complete!")
    print(f"Final Avg Reward (last 50): {np.mean(stats['episode_rewards'][-50:]):.2f}")
    print(f"Success Rate: {eval_stats['success_rate']*100:.1f}%")
    
    # Save model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODELS_DIR, f"{algorithm.lower().replace(' ', '_')}_{timestamp}.pkl")
    agent.save(model_path)
    
    # Visualize
    if visualize:
        print(f"\nVisualizing {algorithm}...")
        visualize_agent(env, agent, num_episodes=5, fps=5)
    
    # Plot training progress
    analyzer = RLAnalyzer()
    plot_path = os.path.join(PLOTS_DIR, f"{algorithm.lower().replace(' ', '_')}_{timestamp}.png")
    analyzer.plot_training_progress(agent, save_path=plot_path)
    
    return agent, stats, eval_stats


def train_all_algorithms(num_episodes: int = 500, visualize_best: bool = True):
    """Train and compare all algorithms."""
    print(f"\n{'='*80}")
    print("Training All Algorithms")
    print(f"{'='*80}\n")
    
    # Create environment
    env = PlatformerEnv(
        grid_size=ENV_CONFIG['grid_size'],
        max_steps=ENV_CONFIG['max_steps']
    )
    
    # Create agents
    agents = {
        'Q-Learning': QLearningAgent(
            actions=env.actions,
            **HYPERPARAMS['Q-Learning']
        ),
        'SARSA': SARSAAgent(
            actions=env.actions,
            **HYPERPARAMS['SARSA']
        ),
        'Monte Carlo': MonteCarloAgent(
            actions=env.actions,
            **HYPERPARAMS['Monte Carlo']
        ),
    }
    
    # Train and compare
    results = compare_algorithms(env, agents, num_episodes=num_episodes)
    
    # Save models
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name, data in results.items():
        model_path = os.path.join(
            MODELS_DIR, 
            f"{name.lower().replace(' ', '_')}_{timestamp}.pkl"
        )
        data['agent'].save(model_path)
    
    # Create visualizations
    analyzer = RLAnalyzer()
    
    # Learning curves
    plot_path = os.path.join(PLOTS_DIR, f"comparison_{timestamp}.png")
    analyzer.plot_learning_curves(results, save_path=plot_path)
    
    # Detailed analysis
    detailed_path = os.path.join(PLOTS_DIR, f"detailed_analysis_{timestamp}.png")
    analyzer.plot_detailed_analysis(results, save_path=detailed_path)
    
    # Summary report
    report_path = os.path.join(LOGS_DIR, f"report_{timestamp}.txt")
    analyzer.create_summary_report(results, save_path=report_path)
    
    # Find best agent
    best_name = max(results.keys(), 
                   key=lambda x: results[x]['eval_stats']['success_rate'])
    best_agent = results[best_name]['agent']
    
    print(f"\nBest Algorithm: {best_name}")
    print(f"Success Rate: {results[best_name]['eval_stats']['success_rate']*100:.1f}%")
    
    # Visualize best agent
    if visualize_best:
        print(f"\nVisualizing best agent ({best_name})...")
        visualize_agent(env, best_agent, num_episodes=5, fps=5)
    
    return results


def demo_environment():
    """Demo the environment with random actions."""
    print("\nDemonstrating Environment with Random Actions")
    print("="*60)
    
    env = PlatformerEnv(grid_size=ENV_CONFIG['grid_size'])
    state = env.reset()
    
    print("\nInitial state:")
    env.render_text()
    
    done = False
    total_reward = 0
    
    input("\nPress Enter to start...")
    
    while not done:
        action = np.random.choice(env.actions)
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        
        print(f"\nAction: {action}, Reward: {reward:.1f}")
        env.render_text()
        
        if env.steps_taken % 20 == 0:
            input("Press Enter to continue...")
        
        state = next_state
    
    print(f"\nEpisode Complete!")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Steps: {info['steps']}")
    print(f"Success: {info['success']}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='RL Platformer Training')
    parser.add_argument(
        '--mode',
        type=str,
        choices=['demo', 'single', 'compare'],
        default='compare',
        help='Execution mode'
    )
    parser.add_argument(
        '--algorithm',
        type=str,
        choices=['Q-Learning', 'SARSA', 'Monte Carlo'],
        default='Q-Learning',
        help='Algorithm to train (for single mode)'
    )
    parser.add_argument(
        '--episodes',
        type=int,
        default=500,
        help='Number of training episodes'
    )
    parser.add_argument(
        '--no-viz',
        action='store_true',
        help='Disable visualization'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("RL PLATFORMER PROJECT")
    print("="*80)
    
    if args.mode == 'demo':
        demo_environment()
    
    elif args.mode == 'single':
        train_single_agent(
            algorithm=args.algorithm,
            num_episodes=args.episodes,
            visualize=not args.no_viz
        )
    
    elif args.mode == 'compare':
        train_all_algorithms(
            num_episodes=args.episodes,
            visualize_best=not args.no_viz
        )
    
    print("\n" + "="*80)
    print("Execution Complete!")
    print(f"Models saved to: {MODELS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")
    print(f"Logs saved to: {LOGS_DIR}")
    print("="*80 + "\n")


if __name__ == "__main__":
    import numpy as np
    main()