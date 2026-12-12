"""Apply explicit external truncation values before RSL-RL masks the GAE trace."""


def transition_rewards(algorithm, rewards, dones, extras):
    if 'time_outs' not in extras:
        return rewards, extras
    mask = extras['time_outs'].bool()
    if not mask.any():
        return rewards, {k:v for k,v in extras.items() if k!='time_outs'}
    # Final observations are supplied before the simulator resets these lanes.
    # The standard RSL-RL 3.1.2 time_outs path uses the preceding state's value.
    final = extras['final_observation']
    if not dones[mask].all():
        raise ValueError('External truncation must mark the rollout transition done')
    values = algorithm.policy.evaluate(final[mask]).reshape(-1)
    result = rewards.clone()
    result[mask] += algorithm.gamma*values
    return result, {k:v for k,v in extras.items() if k!='time_outs'}
