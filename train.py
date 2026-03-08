import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from env import DotEnv

def main():
    # Setup directories
    models_dir = "models/PPO"
    logs_dir = "logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # 1. SB3 Integration & Environment Wrapping
    # We use make_vec_env to create a vectorized environment (can run multiple instances for speed)
    # We wrap it with Monitor to log training metrics.
    from stable_baselines3.common.env_checker import check_env

    env = DotEnv(render_mode=None, size=40)
    check_env(env)
    
    # Passing monitor_dir to make_vec_env automatically creates the Monitor wrapper
    # and saves the training metrics to a CSV file in the logs directory.
    vec_env = make_vec_env(lambda: DotEnv(render_mode=None, size=40), n_envs=1, monitor_dir=logs_dir)

    # 2. PPO Agent Setup (Curriculum Learning)
    # Check if a pre-trained model exists from Phase 2
    pretrained_model_path = f"{models_dir}/ppo_locomotion_final.zip"
    
    if os.path.exists(pretrained_model_path):
        print(f"Found pre-trained model at {pretrained_model_path}. Loading for Curriculum Learning...")
        model = PPO.load(pretrained_model_path, env=vec_env, verbose=1)
    else:
        print("No pre-trained model found. Starting from scratch...")
        # MlpPolicy is a standard fully connected neural network
        model = PPO("MultiInputPolicy", vec_env, verbose=1)

    print("Starting PPO Training for 100k timesteps...")
    
    # EvalCallback evaluates the model periodically during training and saves the best model
    eval_env = Monitor(DotEnv(render_mode=None, size=40))
    # Verifica que este entorno también pase el check
    from stable_baselines3.common.env_checker import check_env
    check_env(eval_env)
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=models_dir,
        log_path=logs_dir, 
        eval_freq=1000,
        deterministic=True, 
        render=False
    )

    print("Probando reset del entorno...")
    test_env = DotEnv(render_mode=None, size=40)
    test_env.reset()
    print("Reset exitoso.")

    # 3. Train the Agent
    # Increased timesteps to 100k to allow agent to learn the 40x40 grid
    model.learn(total_timesteps=100000, callback=eval_callback)
    
    # Save the final model just in case (with a new name for Phase 3)
    model.save(f"{models_dir}/ppo_curriculum_final")
    print("Training complete! Model saved as ppo_curriculum_final.")

    # 4. Final Evaluation
    print("Evaluating the final policy...")
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
    print(f"Mean reward: {mean_reward} +/- {std_reward}")

if __name__ == "__main__":
    main()
