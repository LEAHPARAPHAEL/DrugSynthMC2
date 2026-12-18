set -x
cd ~/.cache/dsmc-benchmark
# docking tools: molscrub (scrub.py) in its own env
uv venv --python 3.12 env-dock && uv pip install --python env-dock/bin/python molscrub rdkit numpy
# BALM
uv venv --python 3.12 env-balm && uv pip install --python env-balm/bin/python torch transformers peft datasets pydantic pyyaml python-dotenv scipy pandas scikit-learn accelerate rdkit sentencepiece safetensors
# DeepSA
uv venv --python 3.12 env-deepsa && uv pip install --python env-deepsa/bin/python "autogluon.multimodal==1.2" rdkit pandas
echo ALL-DONE
