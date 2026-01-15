"""
Monte Carlo Agent Implementation
Episode-based learning algorithm
"""

from .base_agent import TabularAgent
from typing import Tuple, List
from collections import defaultdict


class MonteCarloAgent(TabularAgent):
    """
    Monte Carlo Agent
    
    Update rule:
    G_t = R_{t+1} + γR_{t+2} + γ²R_{t+3} + ...
    Q(s,a) ← average of all returns following (s,a)
    
    Characteristics:
    - Episode-based: Must complete episode before updating
    - No bootstrapping (uses actual returns)
    - Unbiased estimates
    - Higher variance
    """
    
    def __init__(self, actions, gamma=0.95,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
                 first_visit=True):
        super().__init__(
            actions=actions,
            alpha=1.0,  # Not used in MC (uses averaging)
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
            name="Monte Carlo"
        )
        
        self.first_visit = first_visit
        self.episode_memory = []  # Store (s, a, r) tuples
        self.returns = defaultdict(list)  # Store returns for each (s,a)
    
    def reset_episode(self):
        """Reset episode memory."""
        self.episode_memory = []
    
    def store_transition(self, state: Tuple[int, int], action: str, reward: float):
        """Store transition for current episode."""
        self.episode_memory.append((state, action, reward))
    
    def update(self):
        """
        Update Q-values after episode completion.
        Uses every-visit or first-visit MC.
        """
        if len(self.episode_memory) == 0:
            return
        
        G = 0  # Return
        visited_pairs = set()
        
        # Process episode in reverse (backward view)
        for t in range(len(self.episode_memory) - 1, -1, -1):
            state, action, reward = self.episode_memory[t]
            
            # Calculate return
            G = self.gamma * G + reward
            
            state_action_pair = (state, action)
            
            # First-visit MC: only update first occurrence
            if self.first_visit:
                if state_action_pair in visited_pairs:
                    continue
                visited_pairs.add(state_action_pair)
            
            # Store return
            self.returns[state_action_pair].append(G)
            
            # Update Q-value (average of returns)
            self._init_state(state)
            self.q_table[state][action] = sum(self.returns[state_action_pair]) / len(self.returns[state_action_pair])
        
        # Clear episode memory
        self.episode_memory = []


if __name__ == "__main__":
    # Test Monte Carlo agent
    from src.environment.platformer import PlatformerEnv
    
    print("Testing Monte Carlo Agent")
    print("=" * 50)
    
    env = PlatformerEnv(grid_size=10)
    agent = MonteCarloAgent(actions=env.actions)
    
    # Run one episode
    agent.reset_episode()
    state = env.reset()
    done = False
    total_reward = 0
    
    while not done:
        action = agent.select_action(state)
        next_state, reward, done, info = env.step(action)
        agent.store_transition(state, action, reward)
        
        total_reward += reward
        state = next_state
    
    # Update after episode
    agent.update()
    
    print(f"Episode finished!")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Steps: {info['steps']}")
    print(f"Q-table size: {len(agent.q_table)}")
    print(f"Returns tracked: {len(agent.returns)}")