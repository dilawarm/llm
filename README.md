# llm

A basic Python project template that actually works. Nothing fancy, just the stuff you need to get going.

## Table of Contents

- [What's in here](#whats-in-here)
- [Getting started](#getting-started)
- [Development](#development)
- [Docker](#docker)
- [Testing](#testing)
- [Code quality](#code-quality)
- [GitHub Actions](#github-actions)
- [Project structure](#project-structure)

## What's in here

This template gives you a Python 3.13 project with:

- **uv** for dependency management (it's fast)
- **pytest** for testing
- **ruff** for linting and formatting
- **mypy** for type checking
- **Docker** setup that actually builds
- **GitHub Actions** for CI/CD
- **Makefile** for common tasks

## Getting started

Clone this template and make it your own:

```bash
git clone <your-repo>
cd <your-project>
```

or just click the `Use this template` button.

Install dependencies:

```bash
uv run make install
```

That's it. You're ready to code.

## Development

The main code goes in `llm/`. There's already a simple function in `main.py` to get you started.

### Common commands

```bash
# Install everything
uv run make install

# Run tests
uv run make test

# Check your code (linting + type checking)
uv run make check

# Fix formatting issues
uv run make fix

# Run tests with coverage
uv run make coverage
```

### Adding dependencies

Add them to `pyproject.toml` and run:

```bash
uv lock
uv sync
```

## Docker

Build and run with Docker:

```bash
# Build the image
docker build -t llm .

# Run it
docker run -it llm /bin/bash

# Run tests in Docker
docker run --rm llm uv run make test
```

## Training on OpenWebText

Example run (expects `owt_train_tokens.npy` and `owt_valid_tokens.npy` in CWD):

```bash
UV_PYTHON=3.13 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:true \
CUDA_LAUNCH_BLOCKING=1 \
uv run python -m llm.train \
  --train training_data/owt_train_tokens.npy \
  --valid training_data/owt_valid_tokens.npy \
  --seq-len 512 \
  --max-steps 20000
```

The trainer logs to Weights & Biases under project `owt-unet-transformer`, uses bfloat16, gradient accumulation, cosine learning rate schedules, spectral normalization on all linear layers, RoPE+ALiBi positional encoding, U-Net skip gating, sliding-window attention for deeper layers, and hybrid Muon+Adam optimization. It checkpoints every 2000 steps into `checkpoints/`.

Tips for large GPUs (e.g., H100 94GB):
- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation.
- Start with `--batch-size 96` and increase later with `--batch-size-after` or cap via `--max-batch-size`.
- Gradient checkpointing is enabled by default for memory savings.

## Testing

Tests go in the `tests/` folder. The template includes a basic test to make sure everything works.

Run tests:

```bash
uv run make test
```

Get coverage:

```bash
uv run make coverage
```

## Code quality

The template enforces code quality with:

- **ruff** for linting and formatting
- **mypy** for type checking
- **pre-commit** hooks (optional but recommended)

Check everything:

```bash
uv run make check
```

Fix formatting:

```bash
uv run make fix
```

## GitHub Actions

Three workflows are set up:

- **CI**: Runs on every push/PR. Tests your code, checks formatting, runs security scans.
- **Docker**: Builds and publishes Docker images to GitHub Container Registry.
- **Release**: Creates releases when you push version tags.

Just push your code and everything runs automatically.

### Making a release

```bash
git tag v1.0.0
git push origin v1.0.0
```

This triggers the release workflow and publishes your Docker image.

## Project structure

```
llm/
├── llm/          # Your main code
│   ├── __init__.py
│   └── main.py
├── tests/                    # Your tests
│   ├── __init__.py
│   └── test_main.py
├── .github/workflows/        # GitHub Actions
├── Dockerfile               # Docker setup
├── Makefile                 # Common commands
├── pyproject.toml           # Project config and dependencies
├── requirements.txt         # Frozen dependencies
└── README.md               # This file
```

---

That's pretty much it. This template handles the boring setup stuff so you can focus on writing code. Change the name in `pyproject.toml`, update this README, and start building. 