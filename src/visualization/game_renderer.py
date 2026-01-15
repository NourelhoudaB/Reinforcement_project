"""
Pygame-based game renderer for visualizing agent behavior
"""

import pygame
import numpy as np
from typing import Tuple, Optional
import sys


class GameRenderer:
    """Render platformer game using Pygame."""
    
    def __init__(self, env, cell_size=60, fps=10):
        self.env = env
        self.cell_size = cell_size
        self.fps = fps
        
        # Calculate window size
        self.width = env.grid_size * cell_size
        self.height = env.grid_size * cell_size + 100  # Extra space for stats
        
        # Colors
        self.COLORS = {
            'background': (30, 30, 40),
            'grid': (50, 50, 60),
            'agent': (52, 152, 219),
            'goal': (46, 204, 113),
            'obstacle': (231, 76, 60),
            'coin': (241, 196, 15),
            'coin_collected': (100, 100, 100),
            'text': (255, 255, 255),
            'panel': (40, 40, 50),
        }
        
        # Initialize pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("RL Platformer Game")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 28)
        self.font_large = pygame.font.Font(None, 36)
        
        self.running = True
    
    def draw_grid(self):
        """Draw grid lines."""
        for i in range(self.env.grid_size + 1):
            # Vertical lines
            pygame.draw.line(
                self.screen,
                self.COLORS['grid'],
                (i * self.cell_size, 0),
                (i * self.cell_size, self.env.grid_size * self.cell_size),
                1
            )
            # Horizontal lines
            pygame.draw.line(
                self.screen,
                self.COLORS['grid'],
                (0, i * self.cell_size),
                (self.env.grid_size * self.cell_size, i * self.cell_size),
                1
            )
    
    def draw_cell(self, row: int, col: int, color: Tuple[int, int, int], 
                  shape: str = 'rect', margin: int = 5):
        """Draw a cell on the grid."""
        x = col * self.cell_size + margin
        y = row * self.cell_size + margin
        size = self.cell_size - 2 * margin
        
        if shape == 'rect':
            pygame.draw.rect(
                self.screen,
                color,
                (x, y, size, size),
                border_radius=8
            )
        elif shape == 'circle':
            center_x = col * self.cell_size + self.cell_size // 2
            center_y = row * self.cell_size + self.cell_size // 2
            radius = size // 2
            pygame.draw.circle(self.screen, color, (center_x, center_y), radius)
    
    def draw_obstacles(self):
        """Draw obstacles."""
        for obs in self.env.obstacles:
            self.draw_cell(obs[0], obs[1], self.COLORS['obstacle'])
    
    def draw_coins(self):
        """Draw coins."""
        for coin in self.env.coin_positions:
            if coin in self.env.collected_coins:
                # Collected coin (grayed out)
                self.draw_cell(coin[0], coin[1], self.COLORS['coin_collected'], shape='circle')
            else:
                # Active coin
                self.draw_cell(coin[0], coin[1], self.COLORS['coin'], shape='circle')
    
    def draw_goal(self):
        """Draw goal."""
        self.draw_cell(self.env.goal_pos[0], self.env.goal_pos[1], self.COLORS['goal'])
        
        # Draw star symbol
        center_x = self.env.goal_pos[1] * self.cell_size + self.cell_size // 2
        center_y = self.env.goal_pos[0] * self.cell_size + self.cell_size // 2
        star_text = self.font_large.render("★", True, (255, 255, 255))
        star_rect = star_text.get_rect(center=(center_x, center_y))
        self.screen.blit(star_text, star_rect)
    
    def draw_agent(self):
        """Draw agent."""
        self.draw_cell(self.env.agent_pos[0], self.env.agent_pos[1], 
                      self.COLORS['agent'], shape='circle', margin=8)
        
        # Draw eyes
        center_x = self.env.agent_pos[1] * self.cell_size + self.cell_size // 2
        center_y = self.env.agent_pos[0] * self.cell_size + self.cell_size // 2
        
        eye_offset = 8
        eye_radius = 3
        pygame.draw.circle(self.screen, (255, 255, 255), 
                         (center_x - eye_offset, center_y - 5), eye_radius)
        pygame.draw.circle(self.screen, (255, 255, 255),
                         (center_x + eye_offset, center_y - 5), eye_radius)
    
    def draw_stats(self, episode: int, reward: float, steps: int, 
                   epsilon: float, algorithm: str):
        """Draw statistics panel."""
        panel_y = self.env.grid_size * self.cell_size
        
        # Background panel
        pygame.draw.rect(
            self.screen,
            self.COLORS['panel'],
            (0, panel_y, self.width, 100)
        )
        
        # Stats text
        stats_text = [
            f"Algorithm: {algorithm}",
            f"Episode: {episode}  |  Reward: {reward:.1f}  |  Steps: {steps}  |  ε: {epsilon:.3f}",
            f"Coins: {len(self.env.collected_coins)}/{len(self.env.coin_positions)}"
        ]
        
        y_offset = panel_y + 10
        for text in stats_text:
            text_surface = self.font.render(text, True, self.COLORS['text'])
            self.screen.blit(text_surface, (10, y_offset))
            y_offset += 30
    
    def render(self, episode: int = 0, reward: float = 0, 
               epsilon: float = 1.0, algorithm: str = "Agent"):
        """Render current state."""
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                    return False
        
        # Clear screen
        self.screen.fill(self.COLORS['background'])
        
        # Draw game elements
        self.draw_grid()
        self.draw_obstacles()
        self.draw_coins()
        self.draw_goal()
        self.draw_agent()
        
        # Draw stats
        self.draw_stats(episode, reward, self.env.steps_taken, epsilon, algorithm)
        
        # Update display
        pygame.display.flip()
        self.clock.tick(self.fps)
        
        return True
    
    def close(self):
        """Close renderer."""
        pygame.quit()


def visualize_agent(env, agent, num_episodes=10, fps=10):
    """
    Visualize trained agent playing the game.
    
    Args:
        env: Environment
        agent: Trained agent
        num_episodes: Number of episodes to visualize
        fps: Frames per second
    """
    renderer = GameRenderer(env, fps=fps)
    
    print(f"\nVisualizing {agent.name}...")
    print("Press ESC to exit")
    
    for episode in range(num_episodes):
        state = env.reset()
        done = False
        episode_reward = 0
        
        # Render initial state
        if not renderer.render(episode + 1, episode_reward, agent.epsilon, agent.name):
            break
        
        while not done and renderer.running:
            # Select action (greedy)
            action = agent.select_action(state, evaluation=True)
            
            # Take action
            next_state, reward, done, info = env.step(action)
            episode_reward += reward
            
            # Render
            if not renderer.render(episode + 1, episode_reward, agent.epsilon, agent.name):
                break
            
            state = next_state
        
        if not renderer.running:
            break
        
        # Show final state for a moment
        pygame.time.wait(1000)
    
    renderer.close()
    print("Visualization complete!")


if __name__ == "__main__":
    from src.environment.platformer import PlatformerEnv
    from src.agents.q_learning import QLearningAgent
    from src.training.trainer import Trainer
    
    # Create environment
    env = PlatformerEnv(grid_size=10)
    
    # Create and train agent
    print("Training Q-Learning agent...")
    agent = QLearningAgent(actions=env.actions)
    trainer = Trainer(env, agent, verbose=True)
    trainer.train(num_episodes=200)
    
    # Visualize
    print("\nStarting visualization...")
    visualize_agent(env, agent, num_episodes=5, fps=5)