"""
Analysis and plotting utilities for RL experiments
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
import pandas as pd


# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10


class RLAnalyzer:
    """Analyze and plot RL training results."""
    
    def __init__(self):
        self.colors = {
            'Q-Learning': '#3b82f6',
            'SARSA': '#10b981',
            'Monte Carlo': '#f59e0b',
            'DQN': '#8b5cf6',
        }
    
    def plot_learning_curves(self, results: Dict, window: int = 20, 
                            save_path: str = None):
        """
        Plot learning curves for all algorithms.
        
        Args:
            results: Dictionary of {algorithm_name: stats}
            window: Moving average window
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('RL Algorithms Comparison', fontsize=16, fontweight='bold')
        
        # Plot 1: Rewards over episodes
        ax1 = axes[0, 0]
        for name, data in results.items():
            rewards = data['training_stats']['episode_rewards']
            episodes = range(len(rewards))
            
            # Moving average
            if len(rewards) >= window:
                moving_avg = self._moving_average(rewards, window)
                ax1.plot(range(window-1, len(rewards)), moving_avg,
                        label=name, color=self.colors.get(name, 'gray'),
                        linewidth=2)
            else:
                ax1.plot(episodes, rewards, label=name,
                        color=self.colors.get(name, 'gray'), linewidth=2)
        
        ax1.set_xlabel('Episode', fontsize=12)
        ax1.set_ylabel(f'Reward (MA-{window})', fontsize=12)
        ax1.set_title('Learning Curves', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Steps per episode
        ax2 = axes[0, 1]
        for name, data in results.items():
            steps = data['training_stats']['episode_steps']
            if len(steps) >= window:
                moving_avg = self._moving_average(steps, window)
                ax2.plot(range(window-1, len(steps)), moving_avg,
                        label=name, color=self.colors.get(name, 'gray'),
                        linewidth=2)
        
        ax2.set_xlabel('Episode', fontsize=12)
        ax2.set_ylabel(f'Steps (MA-{window})', fontsize=12)
        ax2.set_title('Efficiency (Steps per Episode)', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Final performance comparison
        ax3 = axes[1, 0]
        names = list(results.keys())
        final_rewards = [np.mean(data['training_stats']['episode_rewards'][-50:])
                        for data in results.values()]
        
        bars = ax3.bar(names, final_rewards,
                      color=[self.colors.get(n, 'gray') for n in names])
        ax3.set_ylabel('Average Reward (Last 50)', fontsize=12)
        ax3.set_title('Final Performance', fontsize=14, fontweight='bold')
        ax3.grid(True, axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=10)
        
        # Plot 4: Success rates
        ax4 = axes[1, 1]
        success_rates = [data['eval_stats']['success_rate'] * 100
                        for data in results.values()]
        
        bars = ax4.bar(names, success_rates,
                      color=[self.colors.get(n, 'gray') for n in names])
        ax4.set_ylabel('Success Rate (%)', fontsize=12)
        ax4.set_title('Goal Achievement Rate', fontsize=14, fontweight='bold')
        ax4.set_ylim([0, 100])
        ax4.grid(True, axis='y', alpha=0.3)
        
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_detailed_analysis(self, results: Dict, save_path: str = None):
        """Plot detailed analysis with distributions and statistics."""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Reward distributions
        ax1 = fig.add_subplot(gs[0, :2])
        for name, data in results.items():
            rewards = data['training_stats']['episode_rewards'][-100:]
            ax1.hist(rewards, alpha=0.5, bins=30, label=name,
                    color=self.colors.get(name, 'gray'))
        ax1.set_xlabel('Reward', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Reward Distributions (Last 100 Episodes)', 
                     fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Q-table sizes
        ax2 = fig.add_subplot(gs[0, 2])
        names = []
        q_sizes = []
        for name, data in results.items():
            if hasattr(data['agent'], 'q_table'):
                names.append(name)
                q_sizes.append(len(data['agent'].q_table))
        
        if names:
            bars = ax2.bar(names, q_sizes,
                          color=[self.colors.get(n, 'gray') for n in names])
            ax2.set_ylabel('States Visited', fontsize=12)
            ax2.set_title('Exploration Coverage', fontsize=14, fontweight='bold')
            ax2.grid(True, axis='y', alpha=0.3)
            
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom', fontsize=9)
        
        # 3. Convergence analysis
        ax3 = fig.add_subplot(gs[1, :])
        for name, data in results.items():
            rewards = data['training_stats']['episode_rewards']
            # Calculate cumulative average
            cumavg = np.cumsum(rewards) / (np.arange(len(rewards)) + 1)
            ax3.plot(cumavg, label=name, color=self.colors.get(name, 'gray'),
                    linewidth=2)
        ax3.set_xlabel('Episode', fontsize=12)
        ax3.set_ylabel('Cumulative Average Reward', fontsize=12)
        ax3.set_title('Convergence Analysis', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Statistics table
        ax4 = fig.add_subplot(gs[2, :])
        ax4.axis('tight')
        ax4.axis('off')
        
        # Create statistics table
        table_data = []
        headers = ['Algorithm', 'Avg Reward', 'Std', 'Success %', 'Avg Steps', 'Q-Size']
        
        for name, data in results.items():
            rewards = data['training_stats']['episode_rewards'][-50:]
            steps = data['training_stats']['episode_steps'][-50:]
            success = data['eval_stats']['success_rate'] * 100
            q_size = len(data['agent'].q_table) if hasattr(data['agent'], 'q_table') else 'N/A'
            
            table_data.append([
                name,
                f"{np.mean(rewards):.2f}",
                f"{np.std(rewards):.2f}",
                f"{success:.1f}",
                f"{np.mean(steps):.1f}",
                str(q_size)
            ])
        
        table = ax4.table(cellText=table_data, colLabels=headers,
                         cellLoc='center', loc='center',
                         colWidths=[0.2, 0.15, 0.15, 0.15, 0.15, 0.15])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Color header
        for i in range(len(headers)):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color rows
        for i in range(1, len(table_data) + 1):
            for j in range(len(headers)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
        
        if save_path:
            path = save_path.replace('.png', '_detailed.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            print(f"Detailed plot saved to {path}")
        
        plt.show()
    
    def plot_training_progress(self, agent, save_path: str = None):
        """Plot training progress for a single agent."""
        if not hasattr(agent, 'training_history'):
            print("Agent doesn't have training history")
            return
        
        history = agent.training_history
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{agent.name} Training Progress', 
                    fontsize=16, fontweight='bold')
        
        # Rewards
        ax1 = axes[0, 0]
        rewards = history['rewards']
        ax1.plot(rewards, alpha=0.3, color='lightblue')
        if len(rewards) >= 20:
            moving_avg = self._moving_average(rewards, 20)
            ax1.plot(range(19, len(rewards)), moving_avg, 
                    color='blue', linewidth=2, label='MA-20')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.set_title('Rewards')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Steps
        ax2 = axes[0, 1]
        steps = history['steps']
        ax2.plot(steps, alpha=0.3, color='lightgreen')
        if len(steps) >= 20:
            moving_avg = self._moving_average(steps, 20)
            ax2.plot(range(19, len(steps)), moving_avg,
                    color='green', linewidth=2, label='MA-20')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Steps')
        ax2.set_title('Steps per Episode')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Reward histogram
        ax3 = axes[1, 0]
        ax3.hist(rewards[-100:], bins=30, color='skyblue', edgecolor='black')
        ax3.set_xlabel('Reward')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Reward Distribution (Last 100)')
        ax3.grid(True, alpha=0.3)
        
        # Cumulative performance
        ax4 = axes[1, 1]
        cumavg = np.cumsum(rewards) / (np.arange(len(rewards)) + 1)
        ax4.plot(cumavg, color='purple', linewidth=2)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Cumulative Average Reward')
        ax4.set_title('Convergence')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training progress saved to {save_path}")
        
        plt.show()
    
    def _moving_average(self, data: List[float], window: int) -> np.ndarray:
        """Calculate moving average."""
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    def create_summary_report(self, results: Dict, save_path: str = None):
        """Create comprehensive summary report."""
        report = []
        report.append("=" * 80)
        report.append("RL ALGORITHMS COMPARISON REPORT")
        report.append("=" * 80)
        report.append("")
        
        for name, data in results.items():
            report.append(f"\n{name}")
            report.append("-" * 80)
            
            # Training stats
            rewards = data['training_stats']['episode_rewards']
            steps = data['training_stats']['episode_steps']
            
            report.append(f"Training Episodes: {len(rewards)}")
            report.append(f"Average Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
            report.append(f"Final Performance (last 50): {np.mean(rewards[-50:]):.2f}")
            report.append(f"Average Steps: {np.mean(steps):.1f}")
            
            # Evaluation stats
            eval_stats = data['eval_stats']
            report.append(f"\nEvaluation (100 episodes):")
            report.append(f"  Success Rate: {eval_stats['success_rate']*100:.1f}%")
            report.append(f"  Avg Reward: {eval_stats['avg_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
            report.append(f"  Avg Steps: {eval_stats['avg_steps']:.1f} ± {eval_stats['std_steps']:.1f}")
            report.append(f"  Max Reward: {eval_stats['max_reward']:.2f}")
            report.append(f"  Min Reward: {eval_stats['min_reward']:.2f}")
            
            # Agent-specific info
            if hasattr(data['agent'], 'q_table'):
                report.append(f"\nQ-Table Size: {len(data['agent'].q_table)} states")
            if hasattr(data['agent'], 'epsilon'):
                report.append(f"Final Epsilon: {data['agent'].epsilon:.4f}")
        
        report.append("\n" + "=" * 80)
        
        report_text = "\n".join(report)
        print(report_text)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"\nReport saved to {save_path}")
        
        return report_text


if __name__ == "__main__":
    # Example usage
    print("Analysis and plotting module ready!")
    print("Import this module to analyze your training results.")