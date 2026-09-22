#!/usr/bin/env bash
# GRPO on the agent episode (tools, reward with a cost for reading).
#
#   sbatch scripts/grpo_agent.sh --model data/models/memorised-3.20/merged --out data/models/agent
#
# Requires Saleor to serve the release:  uv run restock saleor up 3.20
#SBATCH --job-name=grpo-agent
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=data/logs/grpo_agent_%j.log
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p data/logs data/models

PYTHON=${PYTHON:-data/envs/vllm/bin/python}
export TOKENIZERS_PARALLELISM=false
export TRL_EXPERIMENTAL_SILENCE=1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

exec "$PYTHON" scripts/grpo_agent.py "$@"
