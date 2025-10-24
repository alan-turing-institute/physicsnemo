#!/bin/sh
#SBATCH --account=vjgo8416-ai-phy-sys    
#SBATCH --qos turing
#SBATCH --time 01:00:00        
#SBATCH --nodes 1        
#SBATCH --gpus 1
#SBATCH --tasks-per-node 8
#SBATCH --job-name nemo_install
module purge
module load baskerville
module load bask-apps/live

# We tried with 3.11 but there was a problem with venv
module load Python/3.10.8-GCCcore-12.2.0

uv venv
source .venv/bin/activate

uv pip install "nvidia-physicsnemo[launch,makani,storage,shardtensor] @ git+https://github.com/NVIDIA/physicsnemo.git@main"

#uv pip install nvidia-physicsnemo
uv pip install -r /bask/homes/l/lhns7268/vjgo8416-ai-phy-sys/physicsnemo/examples/weather/corrdiff/requirements.txt

cd /bask/homes/l/lhns7268/vjgo8416-ai-phy-sys/physicsnemo/examples/weather/corrdiff/
export RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=12355
python train.py --config-name config_training_hrrr_mini_regression.yaml
