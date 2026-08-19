import os
import numpy as np
from parl.utils import CSVLogger, logger
import glob
import torch
import yaml


def load_config(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def get_scenario_files(directory, pattern="**/*.yaml"):
    files = glob.glob(os.path.join(directory, pattern), recursive=True)
    return sorted(files)


def normalize_reward(reward, reward_scale=10.0):
    scaled_reward = reward * reward_scale
    return scaled_reward


def normalize_obs(obs, mean=None, std=None):
    if mean is not None and std is not None:
        return (obs - mean) / (std + 1e-8)
    return obs


def stratified_ratio_indices(data, ratio, stratify_key=None):
    count = len(data["obs"])
    if ratio >= 1.0:
        return np.arange(count, dtype=np.int64)
    if ratio <= 0:
        return np.asarray([], dtype=np.int64)
    if stratify_key is None or stratify_key not in data.files:
        return np.arange(int(count * ratio), dtype=np.int64)

    indices = []
    groups = data[stratify_key]
    for group in np.unique(groups):
        group_indices = np.flatnonzero(groups == group)
        use_count = int(len(group_indices) * ratio)
        if use_count <= 0:
            continue
        selected = np.linspace(0, len(group_indices) - 1, num=use_count, dtype=np.int64)
        indices.append(group_indices[selected])
    if not indices:
        return np.asarray([], dtype=np.int64)
    return np.sort(np.concatenate(indices).astype(np.int64))


def load_offline_data_to_agent(
    agent,
    data_paths,
    ratio=1.0,
    obs_mean=None,
    obs_std=None,
    stratify_key=None,
    reward_scale=10.0,
):
    """
    Loads .npz data files and populates the agent's replay buffer.
    """
    total_transitions = 0

    for path in data_paths:
        if not os.path.exists(path):
            logger.info(f"Warning: Data file not found: {path}")
            continue

        logger.info(f"Loading data from {path}...")
        data = np.load(path)

        obs = normalize_obs(data["obs"], mean=obs_mean, std=obs_std)
        action = data["action"]
        reward = normalize_reward(data["reward"], reward_scale=reward_scale)
        next_obs = normalize_obs(data["next_obs"], mean=obs_mean, std=obs_std)
        terminal = data["terminal"]

        logger.info(
            f"Reward Stats - Min: {reward.min():.4f}, Max: {reward.max():.4f}, Mean: {reward.mean():.4f}"
        )
        logger.info(f"Reward scale: {reward_scale}")

        count = len(obs)
        use_indices = stratified_ratio_indices(data, ratio, stratify_key=stratify_key)
        use_count = len(use_indices)
        if stratify_key is not None and stratify_key in data.files:
            groups = data[stratify_key]
            group_msg = ", ".join(
                "{}:{}/{}".format(group, int(np.sum(groups[use_indices] == group)), int(np.sum(groups == group)))
                for group in np.unique(groups)
            )
            logger.info(
                f"Using {use_count}/{count} transitions (Ratio: {ratio}, stratify_key={stratify_key}, {group_msg})"
            )
        else:
            logger.info(f"Using {use_count}/{count} transitions (Ratio: {ratio})")

        total_transitions += use_count

        for i in use_indices:
            agent.append(obs[i], action[i], reward[i], next_obs[i], terminal[i])

    logger.info(f"Loaded {total_transitions} transitions into ReplayBuffer.")
    logger.info(f"Current Buffer Size: {agent.replay_buffer.size()}")


def load_offline_dataset_bundle_to_agent(
    agent,
    bundle,
    obs_mean=None,
    obs_std=None,
    reward_scale=10.0,
):
    """Load the source and target roles in canonical ratio order."""
    for role in bundle.roles():
        if not role.enabled:
            logger.info(
                f"Skipping dataset role '{role.name}' because its replay ratio is 0."
            )
            continue
        logger.info(
            f"Loading dataset role '{role.name}' with ratio {role.ratio} "
            f"from {len(role.paths)} path(s)."
        )
        load_offline_data_to_agent(
            agent,
            list(role.paths),
            ratio=role.ratio,
            obs_mean=obs_mean,
            obs_std=obs_std,
            stratify_key=role.stratify_key,
            reward_scale=reward_scale,
        )


def _mean_and_clear(values):
    """Average scalar losses with at most one device synchronization."""
    if not values:
        return 0.0
    tensor_value = next(
        (value for value in values if torch.is_tensor(value)), None
    )
    if tensor_value is None:
        result = float(np.mean(values))
    else:
        device = tensor_value.device
        tensors = [
            value.detach().reshape(())
            if torch.is_tensor(value)
            else torch.as_tensor(float(value), device=device)
            for value in values
        ]
        result = float(torch.stack(tensors).mean().detach().cpu().item())
    values.clear()
    return result


def train_offline(
    agent,
    num_steps,
    save_path,
    log_interval=1000,
    log_filename="train_sac_result.csv",
    save_interval=1000,
    save_steps=None,
):
    """
    Trains the agent using data already in the replay buffer.
    """
    os.makedirs(save_path, exist_ok=True)
    model_dir = os.path.join(save_path, "model")
    os.makedirs(model_dir, exist_ok=True)
    csv_logger = CSVLogger(os.path.join(save_path, log_filename))

    requested_save_steps = None
    if save_steps is not None:
        requested_save_steps = {int(step) for step in save_steps}
        invalid_steps = sorted(
            step for step in requested_save_steps if step <= 0 or step > num_steps
        )
        if invalid_steps:
            raise ValueError(
                "save_steps must be within [1, num_steps]; invalid values: {}".format(
                    invalid_steps
                )
            )
        logger.info(
            "Saving requested checkpoints at steps: {}".format(
                sorted(requested_save_steps)
            )
        )

    logger.info(
        "Starting Offline Training for {} steps with log-boundary scalar "
        "synchronization...".format(num_steps)
    )

    critic_losses = []
    actor_losses = []

    for step in range(num_steps):
        critic_loss, actor_loss = agent.learn()
        critic_losses.append(critic_loss)
        actor_losses.append(actor_loss)

        if (step + 1) % log_interval == 0:
            avg_critic = _mean_and_clear(critic_losses)
            avg_actor = _mean_and_clear(actor_losses)
            diagnostics = {}
            if hasattr(agent, "training_diagnostics"):
                diagnostics = agent.training_diagnostics()
                diagnostics = {
                    key: value
                    for key, value in diagnostics.items()
                    if isinstance(value, (int, float, np.integer, np.floating))
                    and np.isfinite(value)
                }
            logger.info(
                f"Step {step+1}, Critic Loss: {avg_critic:.4f}, Actor Loss: {avg_actor:.4f}"
            )
            if diagnostics:
                logger.info("Training diagnostics: {}".format(diagnostics))
            log_record = {
                "step": step + 1,
                "critic_loss": avg_critic,
                "actor_loss": avg_actor,
            }
            log_record.update(diagnostics)
            csv_logger.log_dict(log_record)

        current_step = step + 1
        should_save = (
            current_step in requested_save_steps
            if requested_save_steps is not None
            else save_interval > 0 and current_step % save_interval == 0
        )
        if should_save:
            agent.save(os.path.join(model_dir, f"model_step_{step+1}.ckpt"))

    agent.save(os.path.join(model_dir, "model_final.ckpt"))
    logger.info("Offline Training Completed.")
