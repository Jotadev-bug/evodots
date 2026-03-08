import time
import os
import numpy as np
from stable_baselines3 import PPO
from env import DotEnv

def main():
    print("Loading Trained PPO Agent...")
    
    # Try the new curriculum model first, then baseline best model
    if os.path.exists("models/PPO/ppo_curriculum_final.zip"):
        model_path = "models/PPO/ppo_curriculum_final"
    else:
        model_path = "models/PPO/best_model"
    
    try:
        model = PPO.load(model_path)
        print(f"Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Error: Could not find model at {model_path}. Did you run train.py first?")
        return

    # Initialize environment in human render mode
    env = DotEnv(render_mode="human", size=40)
    
    # Run 5 Evaluation Episodes
    for episode in range(5):
        obs, info = env.reset()
        print(f"Episode {episode + 1}: Agent at {obs['agent']}, Target at {obs['target']}")
        
        step_count = 0
        total_reward = 0.0
        
        while True:
            # Predict the best action; deterministic=True means we take the single best action
            # instead of sampling from a probability distribution.
            action, _states = model.predict(obs, deterministic=True)
            
            # Convert array action to integer
            if isinstance(action, np.ndarray):
                action = int(action.item())
                
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            step_count += 1
            
            # Add a small delay so we can see what's happening
            time.sleep(0.01)
            
            if terminated or truncated:
                print(f"Goal Reached! Steps: {step_count}, Total Reward: {total_reward:.2f}")
                time.sleep(0.5) # Pause briefly before next episode
                break
                
    env.close()
    print("Evaluation completed successfully.")

if __name__ == "__main__":
    main()
