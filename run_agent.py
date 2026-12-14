"""Watch the saved agent play one episode: python run_agent.py --seed 30001."""
import argparse

import gymnasium as gym
import torch

from agent import load_agent

SEED = 4 # FOR TESTING: you can change this to any integer to see a different episode.

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-render", action="store_true", help="Run without a display window")
    args = parser.parse_args()

    torch.set_num_threads(1)
    agent = load_agent(device="cpu")
    env = gym.make("LunarLander-v2", render_mode=None if args.no_render else "human")
    total_reward, steps = 0.0, 0
    try:
        state, info = env.reset(seed=args.seed)
        while True:
            action = agent.select_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
    finally:
        env.close()

    print(f"Episode finished (seed {args.seed})")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Steps: {steps}")
    print("End reason:", "time limit" if truncated else "terminal state")


if __name__ == "__main__":
    main()
