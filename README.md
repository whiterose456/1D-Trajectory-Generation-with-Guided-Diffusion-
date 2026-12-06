# Guided Diffusion for 1D Trajectory Generation

A PyTorch research prototype that learns a distribution over synthetic 1D
motion trajectories using a temporal U-Net and Gaussian diffusion. It supports
style and scalar-goal conditioning, classifier-free guidance (CFG), DDPM/DDIM
sampling, quantitative diagnostics, and a Streamlit visualization.

> **Scope:** this is a synthetic 1D generative-model experiment. It is not a
> validated robot motion planner. The requested endpoint is a soft condition,
> not a hard constraint; obstacles, collision checking, robot dynamics, and
> actuator limits are not implemented.

## What is implemented

- **Temporal denoiser:** residual 1D U-Net with sinusoidal timestep embeddings.
- **Conditioning:** one of three synthetic motion styles plus a scalar goal.
- **Classifier-free guidance:** per-example condition dropout during training.
- **Samplers:** ancestral DDPM and deterministic eta=0 DDIM.
- **Evaluation:** endpoint MAE, acceleration RMS, jerk RMS, mean absolute
  velocity, sample diversity, and finite-value fraction.
- **Dashboard:** Streamlit controls for style, goal, guidance scale, and sampler.

## Quick start

Python 3.10+ is recommended.

~~~bash
git clone https://github.com/whiterose456/1D-Trajectory-Generation-with-Guided-Diffusion-.git
cd 1D-Trajectory-Generation-with-Guided-Diffusion-
pip install -r requirements.txt
~~~

Install the PyTorch build appropriate for your CPU/CUDA environment if needed:
https://pytorch.org/get-started/locally/

### Train

~~~bash
python train.py
~~~

The default run trains on generated synthetic trajectories and writes:
- checkpoints/guided_diffusion_1d.pt — model, optimizer, config, epoch, and loss
  history (legacy weights-only checkpoints remain loadable).
- val_trajectories.png — a small qualitative sample.

### Generate

~~~bash
python sample.py --condition 1 --goal 0.75 --cfg_scale 3.5 --ddim --ddim_steps 50
~~~

Available conditions: 0 linear, 1 S-curve/oscillatory, 2 parabolic.

### Evaluate

~~~bash
python evaluate.py --checkpoint checkpoints/guided_diffusion_1d.pt --samples 32 --goal 0.75 --cfg-scale 3.5 --ddim-steps 50 --seed 42 --output results/benchmark.csv
~~~

Metrics are diagnostics, not proof of physical feasibility. Compare settings
using the same seed and sample count. See docs/research_notes.md for suggested
guidance, sampler, and conditioning ablations.

### Dashboard

~~~bash
streamlit run app.py
~~~

The dashboard requires a trained checkpoint and will stop with an explicit
message if one is missing; it will not silently display random-weight output.

## Classifier-free guidance convention

The implementation uses

~~~text
epsilon_guided = epsilon_unconditional
               + w * (epsilon_conditional - epsilon_unconditional)
~~~

Therefore w=0 is unconditional, w=1 is conditional, and w>1 applies stronger
guidance. Stronger guidance may improve condition adherence but can reduce
diversity or worsen smoothness; evaluate the trade-off empirically.

## Diffusion formulation

For a clean trajectory x_0, the forward process is

~~~text
q(x_t | x_0) = Normal(sqrt(alpha_bar_t) * x_0,
                      (1 - alpha_bar_t) * I)
alpha_t = 1 - beta_t
alpha_bar_t = product(alpha_s, s=1..t)
~~~

The denoiser predicts the injected Gaussian noise using an MSE objective.
DDPM follows the full reverse chain. DDIM selects a smaller set of reverse
timesteps (eta=0) to reduce inference cost.

## Tests

~~~bash
pip install -r requirements-dev.txt
pytest -q
~~~

The tests cover the forward noising equation, DDPM/DDIM output shape and
finiteness, invalid sampling schedules, and odd-length U-Net sequences.

## References

1. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS.
2. Ho, J., & Salimans, T. (2021). *Classifier-Free Diffusion Guidance*. NeurIPS Workshop.
3. Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit Models*. ICLR.
4. Janner, M., et al. (2022). *Planning with Diffusion for Flexible Behavior Synthesis*. ICML.

## License

MIT. See LICENSE.
