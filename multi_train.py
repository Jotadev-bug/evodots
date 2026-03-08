import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from multi_env import MultiDotEnv

def main():
    models_dir = "models/MultiPPO"
    logs_dir = "logs_multi"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    from stable_baselines3.common.env_checker import check_env
    env = MultiDotEnv(render_mode=None, size=40)
    check_env(env)
    
    vec_env = make_vec_env(lambda: MultiDotEnv(render_mode=None, size=40), n_envs=1, monitor_dir=logs_dir)

    print("Starting Multi-Agent PPO Training for 200k timesteps...")
    
    # We train from scratch because the observation/action spaces are drastically different
    # now that we control two agents simultaneously
    model = PPO("MlpPolicy", vec_env, verbose=1, learning_rate=0.0003)

    eval_env = Monitor(MultiDotEnv(render_mode=None, size=40))
    check_env(eval_env)
    
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=models_dir,
        log_path=logs_dir, 
        eval_freq=2000,
        deterministic=True, 
        render=False
    )

    model.learn(total_timesteps=200000, callback=eval_callback)
    
    model.save(f"{models_dir}/ppo_multi_final")
    print("Training complete! Model saved as ppo_multi_final.")

    print("Evaluating the final policy...")
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
    print(f"Mean reward: {mean_reward} +/- {std_reward}")

if __name__ == "__main__":
    main()
