from env import DotEnv

def main():
    print("Starting sanity check: rendering 5 episodes of random actions...")
    env = DotEnv(render_mode="human", size=40)
    
    for episode in range(5):
        obs, info = env.reset()
        print(f"Episode {episode + 1}: Agent at {obs['agent']}, Target at {obs['target']}")
        
        for step in range(1000):
            # Take a random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                print(f"Goal Reached! Steps taken: {step + 1}. Resetting environment...")
                break
                
    env.close()
    print("Sanity check completed successfully.")

if __name__ == "__main__":
    main()
