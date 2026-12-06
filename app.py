"""Streamlit interface for interactive 1D trajectory generation."""
import os
import matplotlib.pyplot as plt
import streamlit as st
import torch

from src.checkpoint import load_model_checkpoint
from src.diffusion import GaussianDiffusion1D
from src.model import Unet1D
from src.utils import plot_trajectories

st.set_page_config(
    page_title="1D Trajectory Generation with Guided Diffusion",
    page_icon="🚀",
    layout="wide",
)
st.title("🚀 1D Trajectory Generation with Guided Diffusion")
st.markdown(
    "Explore conditional trajectory generation with a temporal U-Net, "
    "classifier-free guidance, and DDPM/DDIM sampling."
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = "checkpoints/guided_diffusion_1d.pt"
if not os.path.isfile(checkpoint_path):
    st.error(
        "No trained checkpoint was found. Run python train.py from the project "
        "root, then restart this dashboard. Randomly initialized weights are "
        "not presented as trained generations."
    )
    st.stop()


@st.cache_resource
def load_diffusion_model(path, target_device):
    model = Unet1D(in_dim=1, base_channels=64, channel_mults=(1, 2, 4)).to(target_device)
    checkpoint = load_model_checkpoint(model, path, target_device)
    config = checkpoint.get("config", {}) if checkpoint else {}
    timesteps = config.get("diffusion_timesteps", 500)
    seq_len = config.get("sequence_length", 64)
    diffusion = GaussianDiffusion1D(model, timesteps=timesteps, device=target_device).to(target_device)
    model.eval()
    return diffusion, timesteps, seq_len


diffusion, total_timesteps, sequence_length = load_diffusion_model(checkpoint_path, str(device))
st.sidebar.header("Generation parameters")
style_mapping = {
    "Direct / Linear Smooth": 0,
    "S-Curve / Oscillatory": 1,
    "Parabolic Arc / Overshoot": 2,
}
selected_style = st.sidebar.selectbox("Motion profile", list(style_mapping))
condition = style_mapping[selected_style]
goal = st.sidebar.slider("Requested endpoint goal", -1.0, 1.0, 0.6, 0.05)
cfg_scale = st.sidebar.slider(
    "Classifier-free guidance scale", min_value=0.0, max_value=7.0,
    value=3.5, step=0.5,
    help="0 = unconditional, 1 = conditional, values above 1 strengthen conditioning.",
)
num_samples = st.sidebar.slider("Number of trajectories", 1, 10, 4)
use_ddim = st.sidebar.checkbox("Use fast DDIM sampling", value=True)
ddim_steps = st.sidebar.slider(
    "DDIM sampling steps", min_value=1, max_value=total_timesteps,
    value=min(50, total_timesteps), disabled=not use_ddim,
)

left, right = st.columns([2, 1])
with left:
    st.subheader("Generated trajectories")
    if st.button("✨ Generate trajectories", type="primary"):
        conditions = torch.full((num_samples,), condition, dtype=torch.long, device=device)
        goals = torch.full((num_samples, 1), goal, dtype=torch.float32, device=device)
        with st.spinner("Sampling trajectories..."):
            generated = diffusion.sample(
                (num_samples, 1, sequence_length), cond=conditions, goal=goals,
                cfg_scale=cfg_scale, ddim=use_ddim, ddim_steps=ddim_steps,
            )
        figure = plot_trajectories(
            generated, conditions=conditions, goals=goals,
            title=f"{selected_style} | requested goal={goal:.2f} | CFG={cfg_scale:.1f}",
        )
        st.pyplot(figure)
        plt.close(figure)

with right:
    st.subheader("Model configuration")
    st.markdown(
        f"- **Backbone:** 1D temporal residual U-Net\n"
        f"- **Diffusion steps:** {total_timesteps}\n"
        f"- **Sequence length:** {sequence_length}\n"
        f"- **Sampler:** {'DDIM' if use_ddim else 'DDPM'}\n"
        "- **Conditioning:** motion style + scalar goal\n"
        "- **Guidance:** unconditional/conditional denoiser interpolation"
    )
    st.caption(
        "The requested goal is a soft conditioning signal, not a hard endpoint "
        "constraint. Use the evaluation script to measure endpoint error."
    )
