# Research notes: guided diffusion for 1D trajectories

## Scope and assumptions

This repository is a controlled synthetic experiment, not a validated robotic
motion planner. The dataset contains three hand-designed trajectory families
(linear, oscillatory/S-curve, and parabolic) with additive observation noise.
The model learns a conditional distribution over these synthetic sequences.

The scalar goal is a soft conditioning signal. The reverse diffusion process
does not impose a hard endpoint, velocity, acceleration, collision, or actuator
constraint. Endpoint error must be measured, not assumed to be zero. The current
experiment is one-dimensional and contains no obstacles or robot dynamics model.

## Method

For a clean trajectory x_0, the forward process samples

q(x_t | x_0) = Normal(sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I),

where alpha_t = 1 - beta_t and alpha_bar_t is the cumulative product of alpha.
The U-Net predicts the injected noise with an MSE objective.

Classifier-free guidance is trained by replacing both the style label and goal
with their unconditional values for a random subset of training examples. At
sampling time the implementation uses

epsilon_guided = epsilon_unconditional
               + w * (epsilon_conditional - epsilon_unconditional).

Thus w=0 is unconditional, w=1 is conditional, and w>1 extrapolates toward the
condition. Guidance can improve condition adherence while reducing diversity;
it should be evaluated as a trade-off rather than assumed to improve every metric.

DDPM uses the full reverse chain. DDIM uses a selected subset of diffusion
timesteps with eta=0 in this implementation.

## Reproducible experiments to run

1. **Guidance sweep:** evaluate w in {0, 0.5, 1, 2, 3, 5, 7}. Report endpoint
   MAE, acceleration RMS, jerk RMS, and diversity for every style. Use the same
   sample count and seed for each setting.
2. **Sampler budget:** compare DDPM with DDIM at 10, 25, 50, 100, and 250
   reverse steps. Report wall-clock latency alongside trajectory metrics.
3. **Ablation:** compare unconditional generation, style-only conditioning,
   goal-only conditioning, and joint style+goal conditioning.
4. **Robustness:** repeat each configuration over multiple seeds and report mean
   and standard deviation, not a single favorable run.

Do not add experiment results to the README until they have actually been run
and the command, seed, checkpoint, and settings are recorded.

## Interpretation cautions

- Diversity is not automatically useful diversity; high diversity can include
  poor or implausible samples.
- Lower acceleration/jerk is not always better if the target motion requires
  rapid changes.
- Endpoint accuracy is not a hard constraint or a safety guarantee.
- Synthetic-data performance does not establish performance on real robot data.
