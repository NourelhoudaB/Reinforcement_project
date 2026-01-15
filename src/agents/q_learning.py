"""
Q-Learning Agent Implementation
Off-policy TD control algorithm
"""

from .base_agent import TabularAgent
from typing import Tuple


class QLearningAgent(TabularAgent):
    """
    Q-Learning Agent
    
    Update rule:
    Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]
    
    Characteristics:
    - Off-policy: Learns optimal policy while following ε-greedy
    - Uses max Q-value for next state
    - Fast convergence
    - Can be more aggressive
    """
    
    def __init__(self, actions, alpha=0.1, gamma=0.95,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
        super().__init__(
            actions=actions,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
            name="Q-Learning"
        )
    
    def update(self, state: Tuple[int, int], action: str, 
               reward: float, next_state: Tuple[int, int], done: bool):
        """
        Q-Learning update.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        # Initialize states
        self._init_state(state)
        self._init_state(next_state)
        
        # Current Q-value
        current_q = self.q_table[state][action]
        
        # Max Q-value for next state
        if done:
            max_next_q = 0.0
        else:
            max_next_q = self.get_max_q_value(next_state)
        
        # TD target
        target = reward + self.gamma * max_next_q
        
        # TD error
        td_error = target - current_q
        
        # Update Q-value
        self.q_table[state][action] = current_q + self.alpha * td_error
        
        return td_error


if __name__ == "__main__":
    # Test Q-Learning agent
    from src.environment.platformer_env import PlatformerEnv
    
    print("Testing Q-Learning Agent")
    print("=" * 50)
    
    env = PlatformerEnv(grid_size=10)
    agent = QLearningAgent(actions=env.actions)
    
    # Run one episode
    state = env.reset()
    done = False
    total_reward = 0
    
    while not done:
        action = agent.select_action(state)
        next_state, reward, done, info = env.step(action)
        agent.update(state, action, reward, next_state, done)
        
        total_reward += reward
        state = next_state
    
    print(f"Episode finished!")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Steps: {info['steps']}")
    print(f"Q-table size: {len(agent.q_table)}")