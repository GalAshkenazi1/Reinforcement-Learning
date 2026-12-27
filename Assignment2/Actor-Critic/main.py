import gymnasium as gym

from actor_critic_agent import ActorCriticAgent

def train_actor_critic(agent: ActorCriticAgent, 
                       env_name: str = "CartPole-v1", 
                       num_episodes: int = 500):
    env = gym.make(env_name)
    scores = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        agent.reset_episode()
        done = False
        total_reward = 0.0

        while not done:
            action, log_prob = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.update_step(state, log_prob, reward, next_state, done)

            state = next_state
            total_reward += reward

        scores.append(total_reward)

        if (episode + 1) % 50 == 0:
            avg_score = np.mean(scores[-50:])
            print(f"Episode {episode + 1}/{num_episodes} | Avg Score (last 50): {avg_score:.2f}")

    env.close()
    return scores