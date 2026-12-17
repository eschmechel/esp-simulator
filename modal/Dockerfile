# Image for Part B runs on Modal. Built on Modal's Debian slim base with Python 3.12
# (the base is added by the builder, so there is no FROM line here).
# torch comes from the CPU wheel index: the ROCm pin in pyproject.toml is for the homelab.
# Versions match uv.lock.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir stable-baselines3==2.5.0 lightning==2.5.0.post0 minigrid==3.0.0 imitation==1.0.0 tensorboard==2.19.0 gymnasium==0.29.1 numpy==2.1.3 scikit-learn==1.6.1 "imageio[ffmpeg]==2.37.0" torchmetrics==1.6.2 tqdm
RUN git clone https://github.com/eschmechel/esp-simulator /app && cd /app && git checkout a227a94d49ee9ae01a0f0a1afd12b855ab6f755a && pip install --no-cache-dir --no-deps -e .
