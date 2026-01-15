"""
Base Agent class for all RL algorithms
"""

from abc import ABC, abstractmethod
from typing import Tuple, Any
import numpy as np


class BaseAgent(ABC):
    """Abstract base class for RL agents."""
    
    def __init__(self, actions, name="Agent"):
        self.actions = actions
        self.name = name
        self.training_history = {
            'rewards': [],
            'steps': [],
            'losses': [],
        }
    
    @abstractmethod
    def select_action(self, state: Tuple[int, int], evaluation: bool = False) -> str:
        """
        Select action based on current state.
        
        Args:
            state: Current state
            evaluation: If True, use greedy policy (no exploration)
        
        Returns:
            Selected action
        """
        pass
    
    @abstractmethod
    def update(self, *args, **kwargs):
        """Update agent's knowledge based on experience."""
        pass
    
    @abstractmethod
    def reset_episode(self):
        """Reset agent state at beginning of episode."""
        pass
    
    def decay_epsilon(self, episode: int, total_episodes: int):
        """Decay exploration rate."""
        if hasattr(self, 'epsilon'):
            if hasattr(self, 'epsilon_decay'):
                self.epsilon *= self.epsilon_decay
            else:
                # Linear decay
                self.epsilon = max(
                    self.epsilon_end,
                    self.epsilon_start * (1 - episode / total_episodes)
                )
            self.epsilon = max(self.epsilon_end, self.epsilon)
    
    def add_training_stats(self, reward: float, steps: int, loss: float = None):
        """Add training statistics."""
        self.training_history['rewards'].append(reward)
        self.training_history['steps'].append(steps)
        if loss is not None:
            self.training_history['losses'].append(loss)
    
    def get_stats(self):
        """Get training statistics."""
        return self.training_history
    
    def save(self, filepath: str):
        """Save agent to file."""
        raise NotImplementedError(f"{self.name} save not implemented")
    
    def load(self, filepath: str):
        """Load agent from file."""
        raise NotImplementedError(f"{self.name} load not implemented")


class TabularAgent(BaseAgent):
    """Base class for tabular RL agents (Q-Learning, SARSA, MC)."""
    
    def __init__(self, actions, alpha=0.1, gamma=0.95, 
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995, name="TabularAgent"):
        super().__init__(actions, name)
        
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        # Q-table: {state: {action: value}}
        self.q_table = {}
    
    def _init_state(self, state: Tuple[int, int]):
        """Initialize Q-values for a new state."""
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in self.actions}
    
    def get_q_value(self, state: Tuple[int, int], action: str) -> float:
        """Get Q-value for state-action pair."""
        self._init_state(state)
        return self.q_table[state][action]
    
    def get_max_q_value(self, state: Tuple[int, int]) -> float:
        """Get maximum Q-value for a state."""
        self._init_state(state)
        return max(self.q_table[state].values())
    
    def get_best_action(self, state: Tuple[int, int]) -> str:
        """Get action with highest Q-value."""
        self._init_state(state)
        max_q = self.get_max_q_value(state)
        best_actions = [a for a, q in self.q_table[state].items() if q == max_q]
        return np.random.choice(best_actions)
    
    def select_action(self, state: Tuple[int, int], evaluation: bool = False) -> str:
        """Epsilon-greedy action selection."""
        self._init_state(state)
        
        epsilon = 0.0 if evaluation else self.epsilon
        
        if np.random.random() < epsilon:
            # Explore
            return np.random.choice(self.actions)
        else:
            # Exploit
            return self.get_best_action(state)
    
    def reset_episode(self):
        """Reset episode-specific state."""
        pass  # Tabular methods don't need episode reset
    
    def save(self, filepath: str):
        """Save Q-table."""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'epsilon': self.epsilon,
                'training_history': self.training_history
            }, f)
        print(f"{self.name} saved to {filepath}")
    
    def load(self, filepath: str):
        """Load Q-table."""
        import pickle
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.q_table = data['q_table']
            self.epsilon = data['epsilon']
            self.training_history = data['training_history']
        print(f"{self.name} loaded from {filepath}")