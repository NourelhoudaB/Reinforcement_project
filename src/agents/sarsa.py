"""
SARSA Agent Implementation
On-policy TD control algorithm
"""

from .base_agent import TabularAgent
from typing import Tuple


class SARSAAgent(TabularAgent):
    """
    SARSA Agent (State-Action-Reward-State-Action)
    
    Update rule:
    Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') - Q(s,a)]
    
    Characteristics:
    - On-policy: Learns the policy it's following
    - Uses actual next action (not max)
    - More conservative/safe
    - Better for risky environments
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
            name="SARSA"
        )
    
    def update(self, state: Tuple[int, int], action: str,
               reward: float, next_state: Tuple[int, int], 
               next_action: str, done: bool):
        """
        SARSA update.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            next_action: Next action (selected by policy)
            done: Whether episode is done
        """
        # Initialize states
        self._init_state(state)
        self._init_state(next_state)
        
        # Current Q-value
        current_q = self.q_table[state][action]
        
        # Q-value for next state-action pair
        if done:
            next_q = 0.0
        else:
            next_q = self.q_table[next_state][next_action]
        
        # TD target
        target = reward + self.gamma * next_q
        
        # TD error
        td_error = target - current_q
        
        # Update Q-value
        self.q_table[state][action] = current_q + self.alpha * td_error
        
        return td_error


if __name__ == "__main__":
    # Test SARSA agent
    from src.environment.platformer import PlatformerEnv
    
    print("Testing SARSA Agent")
    print("=" * 50)
    
    env = PlatformerEnv(grid_size=10)
    agent = SARSAAgent(actions=env.actions)
    
    # Run one episode
    state = env.reset()
    action = agent.select_action(state)
    done = False
    total_reward = 0
    
    while not done:
        next_state, reward, done, info = env.step(action)
        next_action = agent.select_action(next_state)
        
        agent.update(state, action, reward, next_state, next_action, done)
        
        total_reward += reward
        state = next_state
        action = next_action
    
    print(f"Episode finished!")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Steps: {info['steps']}")
    print(f"Q-table size: {len(agent.q_table)}")