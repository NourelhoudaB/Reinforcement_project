"""
Training module for RL agents
"""

import numpy as np
from tqdm import tqdm
from typing import Dict, Any
import time


class Trainer:
    """Trainer for RL agents."""
    
    def __init__(self, env, agent, verbose=True):
        self.env = env
        self.agent = agent
        self.verbose = verbose
        self.training_stats = {
            'episode_rewards': [],
            'episode_steps': [],
            'episode_times': [],
            'success_rate': [],
        }
    
    def train_episode(self) -> Dict[str, Any]:
        """Train agent for one episode."""
        state = self.env.reset()
        self.agent.reset_episode()
        
        episode_reward = 0
        episode_steps = 0
        done = False
        start_time = time.time()
        
        # Handle different agent types
        agent_type = self.agent.name
        
        if agent_type == "SARSA":
            # SARSA needs initial action
            action = self.agent.select_action(state)
        
        while not done:
            if agent_type == "Q-Learning":
                # Q-Learning: select, act, update
                action = self.agent.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                self.agent.update(state, action, reward, next_state, done)
            
            elif agent_type == "SARSA":
                # SARSA: act, select next, update
                next_state, reward, done, info = self.env.step(action)
                next_action = self.agent.select_action(next_state)
                self.agent.update(state, action, reward, next_state, next_action, done)
                action = next_action
            
            elif agent_type == "Monte Carlo":
                # Monte Carlo: store transitions
                action = self.agent.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                self.agent.store_transition(state, action, reward)
            
            else:
                # Generic approach
                action = self.agent.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                if hasattr(self.agent, 'update'):
                    self.agent.update(state, action, reward, next_state, done)
            
            episode_reward += reward
            episode_steps += 1
            state = next_state
        
        # Monte Carlo episode update
        if agent_type == "Monte Carlo":
            self.agent.update()
        
        episode_time = time.time() - start_time
        
        return {
            'reward': episode_reward,
            'steps': episode_steps,
            'time': episode_time,
            'success': info.get('success', False),
            'coins_collected': info.get('coins_collected', 0)
        }
    
    def train(self, num_episodes: int, eval_frequency: int = 50,
              eval_episodes: int = 10) -> Dict[str, Any]:
        """
        Train agent for multiple episodes.
        
        Args:
            num_episodes: Number of training episodes
            eval_frequency: Evaluate every N episodes
            eval_episodes: Number of episodes for evaluation
        
        Returns:
            Training statistics
        """
        print(f"\nTraining {self.agent.name} for {num_episodes} episodes...")
        print("=" * 60)
        
        iterator = tqdm(range(num_episodes), desc=f"Training {self.agent.name}") if self.verbose else range(num_episodes)
        
        for episode in iterator:
            # Train one episode
            episode_stats = self.train_episode()
            
            # Decay epsilon
            self.agent.decay_epsilon(episode, num_episodes)
            
            # Store stats
            self.training_stats['episode_rewards'].append(episode_stats['reward'])
            self.training_stats['episode_steps'].append(episode_stats['steps'])
            self.training_stats['episode_times'].append(episode_stats['time'])
            
            # Update progress bar
            if self.verbose and (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.training_stats['episode_rewards'][-10:])
                avg_steps = np.mean(self.training_stats['episode_steps'][-10:])
                iterator.set_postfix({
                    'Avg Reward': f'{avg_reward:.2f}',
                    'Avg Steps': f'{avg_steps:.1f}',
                    'Epsilon': f'{self.agent.epsilon:.3f}'
                })
            
            # Evaluate periodically
            if (episode + 1) % eval_frequency == 0:
                eval_stats = self.evaluate(eval_episodes)
                self.training_stats['success_rate'].append(eval_stats['success_rate'])
                
                if self.verbose:
                    print(f"\n[Episode {episode + 1}] Evaluation:")
                    print(f"  Success Rate: {eval_stats['success_rate']*100:.1f}%")
                    print(f"  Avg Reward: {eval_stats['avg_reward']:.2f}")
                    print(f"  Avg Steps: {eval_stats['avg_steps']:.1f}")
        
        print(f"\n{self.agent.name} training complete!")
        print("=" * 60)
        
        return self.training_stats
    
    def evaluate(self, num_episodes: int = 100) -> Dict[str, float]:
        """
        Evaluate trained agent.
        
        Args:
            num_episodes: Number of evaluation episodes
        
        Returns:
            Evaluation statistics
        """
        rewards = []
        steps_list = []
        success_count = 0
        
        for _ in range(num_episodes):
            state = self.env.reset()
            total_reward = 0
            done = False
            
            while not done:
                # Use greedy policy (no exploration)
                action = self.agent.select_action(state, evaluation=True)
                next_state, reward, done, info = self.env.step(action)
                total_reward += reward
                state = next_state
            
            rewards.append(total_reward)
            steps_list.append(info['steps'])
            if info.get('success', False):
                success_count += 1
        
        return {
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'avg_steps': np.mean(steps_list),
            'std_steps': np.std(steps_list),
            'success_rate': success_count / num_episodes,
            'max_reward': np.max(rewards),
            'min_reward': np.min(rewards),
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return self.training_stats


def compare_algorithms(env, agents: Dict[str, Any], num_episodes: int = 500) -> Dict[str, Any]:
    """
    Compare multiple algorithms.
    
    Args:
        env: Environment
        agents: Dictionary of {name: agent}
        num_episodes: Training episodes
    
    Returns:
        Comparison results
    """
    results = {}
    
    for name, agent in agents.items():
        print(f"\n{'='*60}")
        print(f"Training {name}")
        print(f"{'='*60}")
        
        trainer = Trainer(env, agent, verbose=True)
        stats = trainer.train(num_episodes)
        
        # Final evaluation
        print(f"\nFinal Evaluation for {name}...")
        eval_stats = trainer.evaluate(num_episodes=100)
        
        results[name] = {
            'training_stats': stats,
            'eval_stats': eval_stats,
            'agent': agent
        }
        
        print(f"\n{name} Results:")
        print(f"  Final Avg Reward: {np.mean(stats['episode_rewards'][-50:]):.2f}")
        print(f"  Success Rate: {eval_stats['success_rate']*100:.1f}%")
        print(f"  Q-table Size: {len(agent.q_table) if hasattr(agent, 'q_table') else 'N/A'}")
    
    return results


if __name__ == "__main__":
    from src.environment.platformer import PlatformerEnv
    from src.agents.q_learning import QLearningAgent
    from src.agents.sarsa import SARSAAgent
    from src.agents.monte_carlo import MonteCarloAgent
    
    # Create environment
    env = PlatformerEnv(grid_size=10)
    
    # Create agents
    agents = {
        'Q-Learning': QLearningAgent(actions=env.actions),
        'SARSA': SARSAAgent(actions=env.actions),
        'Monte Carlo': MonteCarloAgent(actions=env.actions),
    }
    
    # Compare algorithms
    results = compare_algorithms(env, agents, num_episodes=300)
    
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    for name, data in results.items():
        final_reward = np.mean(data['training_stats']['episode_rewards'][-50:])
        success_rate = data['eval_stats']['success_rate']
        print(f"\n{name}:")
        print(f"  Final Performance: {final_reward:.2f}")
        print(f"  Success Rate: {success_rate*100:.1f}%")