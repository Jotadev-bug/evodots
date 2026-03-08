import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

class DotEnv(gym.Env):
    """
    Single-agent environment where a dot must survive by eating food.
    Energy depletes every step. Reaching food restores energy and spawns new food.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 120}

    def __init__(self, render_mode=None, size=40):
        super().__init__()
        self.size = size
        self.window_size = 800
        
        self.max_steps = 200 
        self.current_step = 0
        self.max_energy = 100.0
        self.current_energy = self.max_energy

        self.observation_space = spaces.Dict({
            "agent": spaces.Box(low=0, high=size - 1, shape=(2,), dtype=np.int32),
            "target": spaces.Box(low=0, high=size - 1, shape=(2,), dtype=np.int32),
            "energy": spaces.Box(low=0, high=self.max_energy, shape=(1,), dtype=np.float32),
        })

        self.action_space = spaces.Discrete(4)
        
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
        return {
            "agent": np.array(self._agent_location, dtype=np.int32),
            "target": np.array(self._target_location, dtype=np.int32),
            "energy": np.array([self.current_energy], dtype=np.float32),
        }

    def _get_info(self):
        distance = np.linalg.norm(self._agent_location - self._target_location, ord=1)
        return {"distance": distance, "energy": getattr(self, "current_energy", 0)}
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.current_energy = self.max_energy

        self._agent_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
        
        self._target_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
        while np.array_equal(self._target_location, self._agent_location):
            self._target_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        self.current_step += 1
        self.current_energy -= 1.0
        
        direction = self._action_to_direction[action]
        self._agent_location = np.clip(self._agent_location + direction, 0, self.size - 1).astype(np.int32)
        
        distance = np.linalg.norm(self._agent_location - self._target_location, ord=1)
        ate_food = bool(np.array_equal(self._agent_location, self._target_location))
        
        truncated = bool(self.current_step >= self.max_steps)
        terminated = bool(self.current_energy <= 0)
        
        reward = 0.0
        
        if ate_food:
            reward += 50.0 
            self.current_energy = min(self.max_energy, self.current_energy + 20.0)
            self._target_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
            while np.array_equal(self._target_location, self._agent_location):
                self._target_location = self.np_random.integers(0, self.size, size=(2,), dtype=np.int32)
        else:
            reward += float(-0.1 - (distance * 0.05))
            
        if terminated:
            reward -= 100.0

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

        # Grid lines
        for x in range(self.size + 1):
            pygame.draw.line(canvas, (40, 40, 50), (0, pix_square_size * x), (self.window_size, pix_square_size * x), width=2)
            pygame.draw.line(canvas, (40, 40, 50), (pix_square_size * x, 0), (pix_square_size * x, self.window_size), width=2)

        # Target (Pastel green rounded square)
        target_rect = pygame.Rect(
            pix_square_size * self._target_location + pix_square_size * 0.1,
            (pix_square_size * 0.8, pix_square_size * 0.8),
        )
        pygame.draw.rect(canvas, (46, 204, 113), target_rect, border_radius=int(pix_square_size * 0.2))
        pygame.draw.rect(canvas, (39, 174, 96), target_rect, width=3, border_radius=int(pix_square_size * 0.2))
        
        # Agent (Pastel blue circle)
        agent_center = (self._agent_location + 0.5) * pix_square_size
        agent_radius = pix_square_size / 2.5
        pygame.draw.circle(canvas, (52, 152, 219), agent_center, agent_radius)
        pygame.draw.circle(canvas, (41, 128, 185), agent_center, agent_radius, width=3)

        # Energy Bar
        bar_width = self.window_size * 0.8
        bar_height = 20
        bar_x = (self.window_size - bar_width) / 2
        bar_y = 10
        pygame.draw.rect(canvas, (192, 57, 43), (bar_x, bar_y, bar_width, bar_height), border_radius=5)
        energy_ratio = max(0.0, getattr(self, "current_energy", 0) / getattr(self, "max_energy", 100.0))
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