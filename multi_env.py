import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

class MultiDotEnv(gym.Env):
    """
    A flattened multi-agent environment where two agents share an energy pool
    and must coordinate to eat a 'Heavy Food'.
    
    This is wrapped as a regular gym.Env so SB3 can use it directly
    by predicting a MultiDiscrete action.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None, size=40):
        super().__init__()
        self.size = size
        self.window_size = 800
        
        self.max_steps = 200 
        self.current_step = 0
        self.max_energy = 200.0
        self.current_energy = self.max_energy

        self.observation_space = spaces.Box(
            low=0, 
            high=max(size - 1, self.max_energy), 
            shape=(9,), 
            dtype=np.float32
        )

        self.action_space = spaces.MultiDiscrete([4, 4])
        
        self._action_to_direction = {
            0: np.array([1, 0]),
            1: np.array([0, -1]),
            2: np.array([-1, 0]),
            3: np.array([0, 1]),
        }

        self.render_mode = render_mode
        self.window = None
        self.clock = None

    def _get_obs(self):
        return np.array([
            self._agent_0_location[0],
            self._agent_0_location[1],
            self._agent_1_location[0],
            self._agent_1_location[1],
            self._target_location[0],
            self._target_location[1],
            self.current_energy,
            self._prev_action_0,
            self._prev_action_1
        ], dtype=np.float32)

    def _get_info(self):
        dist0 = np.linalg.norm(self._agent_0_location - self._target_location, ord=1)
        dist1 = np.linalg.norm(self._agent_1_location - self._target_location, ord=1)
        return {"dist_0": dist0, "dist_1": dist1, "energy": self.current_energy}
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.current_energy = self.max_energy
        self._prev_action_0 = 0
        self._prev_action_1 = 0

        self._agent_0_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
        
        self._agent_1_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
        while np.array_equal(self._agent_1_location, self._agent_0_location):
            self._agent_1_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
            
        self._target_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
        while np.array_equal(self._target_location, self._agent_0_location) or np.array_equal(self._target_location, self._agent_1_location):
            self._target_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        self.current_step += 1
        self.current_energy -= 1.0
        
        direction_0 = self._action_to_direction[action[0]]
        direction_1 = self._action_to_direction[action[1]]
        
        self._agent_0_location = np.clip(self._agent_0_location + direction_0, 0, self.size - 1).astype(np.int32)
        self._agent_1_location = np.clip(self._agent_1_location + direction_1, 0, self.size - 1).astype(np.int32)
        
        dist_0 = np.linalg.norm(self._agent_0_location - self._target_location, ord=1)
        dist_1 = np.linalg.norm(self._agent_1_location - self._target_location, ord=1)
        
        agent_0_ready = dist_0 <= 1
        agent_1_ready = dist_1 <= 1
        ate_heavy_food = agent_0_ready and agent_1_ready
        
        truncated = bool(self.current_step >= self.max_steps)
        terminated = bool(self.current_energy <= 0)
        
        reward = 0.0
        
        if ate_heavy_food:
            reward += 100.0
            self.current_energy = min(self.max_energy, self.current_energy + 100.0)
            self._target_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
        else:
            reward += float(-0.5 - (dist_0 * 0.05) - (dist_1 * 0.05))
            
            if agent_0_ready and not agent_1_ready:
                reward += 2.0
            if agent_1_ready and not agent_0_ready:
                reward += 2.0
                
            if self.current_step > 1:
                if action[0] == (self._prev_action_0 + 2) % 4:
                    reward -= 1.0
                if action[1] == (self._prev_action_1 + 2) % 4:
                    reward -= 1.0

        if terminated:
            reward -= 100.0
            
        self._prev_action_0 = action[0]
        self._prev_action_1 = action[1]

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()
        elif self.render_mode == "human":
            self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((20, 20, 30))
        pix_square_size = self.window_size / self.size

        for x in range(self.size + 1):
            pygame.draw.line(canvas, (40, 40, 50), (0, pix_square_size * x), (self.window_size, pix_square_size * x), width=2)
            pygame.draw.line(canvas, (40, 40, 50), (pix_square_size * x, 0), (pix_square_size * x, self.window_size), width=2)

        # Draw Heavy Food
        target_rect = pygame.Rect(pix_square_size * self._target_location, (pix_square_size, pix_square_size))
        pygame.draw.rect(canvas, (241, 196, 15), target_rect)
        pygame.draw.rect(canvas, (243, 156, 18), target_rect, width=3)
        
        # Agent 0
        agent_0_center = (self._agent_0_location + 0.5) * pix_square_size
        agent_radius = pix_square_size / 2.5
        pygame.draw.circle(canvas, (0, 255, 255), agent_0_center, agent_radius)
        pygame.draw.circle(canvas, (0, 200, 200), agent_0_center, agent_radius, width=3)

        # Agent 1
        agent_1_center = (self._agent_1_location + 0.5) * pix_square_size
        pygame.draw.circle(canvas, (255, 0, 255), agent_1_center, agent_radius)
        pygame.draw.circle(canvas, (200, 0, 200), agent_1_center, agent_radius, width=3)

        # Energy Bar
        bar_width = self.window_size * 0.8
        bar_height = 20
        bar_x = (self.window_size - bar_width) / 2
        bar_y = 10
        pygame.draw.rect(canvas, (192, 57, 43), (bar_x, bar_y, bar_width, bar_height), border_radius=5)
        energy_ratio = max(0.0, self.current_energy / self.max_energy)
        if energy_ratio > 0:
            pygame.draw.rect(canvas, (46, 204, 113), (bar_x, bar_y, bar_width * energy_ratio, bar_height), border_radius=5)
        pygame.draw.rect(canvas, (236, 240, 241), (bar_x, bar_y, bar_width, bar_height), width=2, border_radius=5)

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
