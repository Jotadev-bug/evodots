import time
import os
import numpy as np
from stable_baselines3 import PPO
from multi_env import MultiDotEnv

def main():
    print("Loading Trained Multi-Agent PPO...")
    
    if os.path.exists("models/MultiPPO/ppo_multi_final.zip"):
        model_path = "models/MultiPPO/ppo_multi_final"
    else:
        model_path = "models/MultiPPO/best_model"
    
    try:
        model = PPO.load(model_path)
        print(f"Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Error: Could not find model at {model_path}. Did you run multi_train.py first?")
        return

    # Visualizer
    env = MultiDotEnv(render_mode="human", size=40)
    
    for episode in range(5):
        obs, info = env.reset()
        print(f"\n--- Episode {episode + 1} ---")
        
        step_count = 0
        total_reward = 0.0
        
        while True:
            action, _states = model.predict(obs, deterministic=True)
                
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            step_count += 1
            
            # Watch it a bit more slowly so we can see if they wait for each other
            time.sleep(0.04)
            
            if terminated or truncated:
                print(f"Episode Ended! Steps: {step_count}, Total Reward: {total_reward:.2f}")
                time.sleep(0.5)
                break
                
    env.close()
    print("Evaluation completed successfully.")

if __name__ == "__main__":
    main()
