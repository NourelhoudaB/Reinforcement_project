"""
Platformer Game Environment for Reinforcement Learning
"""

import numpy as np
from typing import Tuple, List, Set
import copy


class PlatformerEnv:
    """
    Grid-based platformer environment for RL agents.
    
    State Space: (row, col) positions on grid
    Action Space: [UP, DOWN, LEFT, RIGHT, STAY]
    
    Rewards:
        - Reach goal: +100
        - Collect coin: +20
        - Move closer to goal: +1
        - Move away from goal: -1
        - Hit obstacle: -10
    """
    
    def __init__(self, grid_size: int = 10, max_steps: int = 200):
        self.grid_size = grid_size
        self.max_steps = max_steps
        
        # Define positions
        self.start_pos = (0, 0)
        self.goal_pos = (grid_size - 1, grid_size - 1)
        
        # Obstacles
        self.obstacles = [
            (2, 2), (3, 3), (4, 4), (5, 5),
            (6, 3), (7, 6), (3, 7), (8, 2)
        ]
        
        # Coins
        self.coin_positions = [
            (1, 3), (4, 1), (7, 2), (2, 8), (8, 5)
        ]
        
        # Actions
        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'STAY']
        self.action_space = len(self.actions)
        self.action_effects = {
            'UP': (-1, 0),
            'DOWN': (1, 0),
            'LEFT': (0, -1),
            'RIGHT': (0, 1),
            'STAY': (0, 0)
        }
        
        # State
        self.agent_pos = None
        self.collected_coins = None
        self.steps_taken = 0
        
        # Initialize
        self.reset()
    
    def reset(self) -> Tuple[int, int]:
        """Reset environment to initial state."""
        self.agent_pos = list(self.start_pos)
        self.collected_coins = set()
        self.steps_taken = 0
        return tuple(self.agent_pos)
    
    def is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """Check if position is valid (within bounds and not obstacle)."""
        row, col = pos
        
        # Check bounds
        if row < 0 or row >= self.grid_size:
            return False
        if col < 0 or col >= self.grid_size:
            return False
        
        # Check obstacles
        if tuple(pos) in self.obstacles:
            return False
        
        return True
    
    def get_next_position(self, action: str) -> Tuple[int, int]:
        """Calculate next position based on action."""
        delta_row, delta_col = self.action_effects[action]
        new_row = self.agent_pos[0] + delta_row
        new_col = self.agent_pos[1] + delta_col
        return (new_row, new_col)
    
    def step(self, action: str) -> Tuple[Tuple[int, int], float, bool, dict]:
        """
        Execute action in environment.
        
        Returns:
            next_state: (row, col)
            reward: float
            done: bool
            info: dict with additional information
        """
        self.steps_taken += 1
        
        old_pos = tuple(self.agent_pos)
        next_pos = self.get_next_position(action)
        
        # Check if move is valid
        if self.is_valid_position(next_pos):
            self.agent_pos = list(next_pos)
            moved = True
        else:
            moved = False
            next_pos = old_pos
        
        # Calculate reward
        reward = self._calculate_reward(old_pos, next_pos, moved)
        
        # Check termination
        done = self._is_terminal(next_pos)
        
        # Additional info
        info = {
            'coins_collected': len(self.collected_coins),
            'steps': self.steps_taken,
            'success': next_pos == self.goal_pos
        }
        
        return next_pos, reward, done, info
    
    def _calculate_reward(self, old_pos: Tuple[int, int], 
                         new_pos: Tuple[int, int], moved: bool) -> float:
        """Calculate reward for state transition."""
        
        # Invalid move (hit wall/obstacle)
        if not moved:
            return -10.0
        
        # Reached goal
        if new_pos == self.goal_pos:
            return 100.0
        
        # Collected coin
        if new_pos in self.coin_positions and new_pos not in self.collected_coins:
            self.collected_coins.add(new_pos)
            return 20.0
        
        # Distance-based reward (encourage moving toward goal)
        old_distance = self._manhattan_distance(old_pos, self.goal_pos)
        new_distance = self._manhattan_distance(new_pos, self.goal_pos)
        
        if new_distance < old_distance:
            return 1.0  # Moving closer
        elif new_distance > old_distance:
            return -1.0  # Moving away
        else:
            return -0.5  # Standing still or sideways
    
    def _manhattan_distance(self, pos1: Tuple[int, int], 
                           pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _is_terminal(self, pos: Tuple[int, int]) -> bool:
        """Check if state is terminal."""
        # Reached goal
        if pos == self.goal_pos:
            return True
        
        # Max steps exceeded
        if self.steps_taken >= self.max_steps:
            return True
        
        return False
    
    def get_state_space_size(self) -> int:
        """Return size of state space."""
        return self.grid_size * self.grid_size
    
    def render_text(self):
        """Render environment as text."""
        grid = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        
        # Add obstacles
        for obs in self.obstacles:
            grid[obs[0]][obs[1]] = '#'
        
        # Add coins
        for coin in self.coin_positions:
            if coin not in self.collected_coins:
                grid[coin[0]][coin[1]] = 'C'
        
        # Add goal
        grid[self.goal_pos[0]][self.goal_pos[1]] = 'G'
        
        # Add agent
        grid[self.agent_pos[0]][self.agent_pos[1]] = 'A'
        
        # Print
        print("\n" + "=" * (self.grid_size * 2 + 1))
        for row in grid:
            print(" " + " ".join(row))
        print("=" * (self.grid_size * 2 + 1))
        print(f"Steps: {self.steps_taken}, Coins: {len(self.collected_coins)}/{len(self.coin_positions)}")
    
    def get_state_representation(self) -> np.ndarray:
        """Get numerical state representation for neural networks."""
        # Flatten position
        state = np.zeros(self.grid_size * self.grid_size)
        idx = self.agent_pos[0] * self.grid_size + self.agent_pos[1]
        state[idx] = 1.0
        return state
    
    def clone(self):
        """Create a deep copy of the environment."""
        return copy.deepcopy(self)


if __name__ == "__main__":
    # Test environment
    env = PlatformerEnv(grid_size=10)
    
    print("Testing Platformer Environment")
    print("=" * 50)
    
    state = env.reset()
    env.render_text()
    
    # Random episode
    print("\nRunning random episode...")
    done = False
    total_reward = 0
    
    while not done:
        action = np.random.choice(env.actions)
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        
        if env.steps_taken % 20 == 0:
            print(f"\nStep {env.steps_taken}:")
            env.render_text()
    
    print(f"\nEpisode finished!")
    print(f"Total reward: {total_reward}")
    print(f"Success: {info['success']}")
    print(f"Coins collected: {info['coins_collected']}")