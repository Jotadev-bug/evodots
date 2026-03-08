import time
import os
import numpy as np
import imageio
from stable_baselines3 import PPO
from env import DotEnv
from multi_env import MultiDotEnv

def generate_gif(env_class, model_path, output_name, episodes=2, is_multi=False):
    """Generates a GIF of the agent(s) playing the specified environment."""
    print(f"Generating GIF for {output_name}...")
    
    # Render mode is rgb_array so we can capture the raw pixels
    env = env_class(render_mode="rgb_array", size=40)
    
    try:
        model = PPO.load(model_path)
    except FileNotFoundError:
        print(f"Warning: Model not found at {model_path}. Skipping.")
        return

    frames = []
    
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        
        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            
            if is_multi and isinstance(action, np.ndarray) and action.ndim == 1:
                # MultiDiscrete actions are arrays, don't cast to int
                pass
            elif isinstance(action, np.ndarray):
                action = int(action.item())
                
            obs, _, done, truncated, _ = env.step(action)
            
            # Capture frame
            frame = env.render()
            frames.append(frame)

    env.close()
    
    if frames:
        os.makedirs("media", exist_ok=True)
        # Using a slightly lower fps for smaller file size
        imageio.mimsave(f"media/{output_name}.gif", frames, fps=20)
        print(f"Saved media/{output_name}.gif")

if __name__ == "__main__":
    # 1. Baseline Locomotion & Survival Agent
    # If the Phase 3 curriculum model exists, it shows survival behavior.
    # Otherwise fallback to the Phase 2 best model.
    single_model_path = "models/PPO/ppo_curriculum_final"
    if not os.path.exists(f"{single_model_path}.zip"):
        single_model_path = "models/PPO/best_model"
        
    generate_gif(
        env_class=DotEnv, 
        model_path=single_model_path, 
        output_name="single_agent_survival",
        episodes=2
    )
    
    # 2. Multi-Agent Cooperative
    generate_gif(
        env_class=MultiDotEnv, 
        model_path="models/MultiPPO/ppo_multi_final", 
        output_name="coop_agents",
        episodes=1,
        is_multi=True
    )
