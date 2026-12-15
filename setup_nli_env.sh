#!/usr/bin/env bash
# One-time: Python env for the NLI scripts (separate from the llama.cpp env). Needs internet for Hugging Face.
set -euo pipefail
export HOME=${HOME:-/home/$(id -un)}; export PATH=$HOME/.local/bin:$PATH
rm -rf ~/venv_nli; uv venv ~/venv_nli --python 3.12
uv pip install --python ~/venv_nli/bin/python torch transformers sentencepiece protobuf huggingface_hub scipy pandas numpy
~/venv_nli/bin/python -c "import torch,transformers;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'transformers',transformers.__version__)"
