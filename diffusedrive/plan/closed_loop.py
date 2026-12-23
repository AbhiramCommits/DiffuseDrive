"""One-shot plan check on the synthetic scenes.

Each scene is planned once and the plan is compared with the other agents' futures; nothing is
fed back. The closed-loop simulator is in :mod:`diffusedrive.plan.simulate`.
"""

import numpy as np

from diffusedrive.data.collate import collate_batch


def run_episodes(
    planner,
    dataset,
    n_episodes: int = 100,
    seed: int = 0,
) -> dict:
    """Plan once per scene. Return metrics."""
    np.random.seed(seed)

    episodes = min(n_episodes, len(dataset))
    collision_count = 0
    offroad_count = 0
    progress_sum = 0.0
    jerk_sum = 0.0

    for i in range(episodes):
        # Batch of one, with the dtypes the models expect (long agent_type, bool masks)
        sample = collate_batch([dataset[i]])

        ego_idx = int(sample["ego_index"][0])
        gt_fut = sample["agent_fut"].numpy()[0]  # [A, T_fut, 2] (all agents)

        plan = planner.plan(
            sample["agent_hist"],
            sample["agent_hist_mask"],
            sample["agent_type"],
            sample["map_polylines"],
            sample["map_mask"],
            ego_idx=ego_idx,
        )

        # Evaluate
        # Collision: check against GT other agents, at most once per episode
        steps = min(len(plan), gt_fut.shape[1])
        others = np.delete(gt_fut, ego_idx, axis=0)[:, :steps]
        distance = np.linalg.norm(others - plan[None, :steps], axis=-1)
        collision_count += int((distance < 1.0).any())

        # Progress: forward distance
        progress = np.linalg.norm(plan[-1] - plan[0])
        progress_sum += progress

        # Jerk
        if len(plan) > 3:
            vel = np.diff(plan, axis=0)
            accel = np.diff(vel, axis=0)
            jerk = np.diff(accel, axis=0)
            jerk_sum += np.linalg.norm(jerk) / max(1.0, len(jerk))

        # Offroad
        for pos in plan:
            if pos[0] < -50 or pos[0] > 50 or pos[1] < -50 or pos[1] > 50:
                offroad_count += 1
                break

    return {
        "collision_rate": collision_count / max(1, episodes),
        "offroad_rate": offroad_count / max(1, episodes),
        "mean_progress": progress_sum / max(1, episodes),
        "mean_jerk": jerk_sum / max(1, episodes),
    }
