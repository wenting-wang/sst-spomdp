#!/bin/bash -l
#SBATCH --job-name=TeSBI-HDBM
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --exclusive                  
#SBATCH --gres=gpu:2
#SBATCH --mem=0
#SBATCH --cpus-per-task=48
#SBATCH --time=24:00:00
#SBATCH --output=slurm_tesbi_hdbm-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=wenting.wang.cd@outlook.com

set -eo pipefail

# ==============================================================================
# 0. TEST PIPELINE CONFIGURATION
# ==============================================================================
# N_SIMS=100
# GRID_POINTS=10
# EPOCHS=2
# BATCH_SIZE=32
# REC_K=5
# REC_NUM_POST=100

# # ==============================================================================
# # 1. PIPELINE CONFIGURATION
# # ==============================================================================
N_SIMS=20000
GRID_POINTS=21
EPOCHS=1000
BATCH_SIZE=128
REC_K=100
REC_NUM_POST=2000

MODEL_FILE="tesbi_hdbm_8p_v5"

# RAW_DATA_DIR="/u/wenwang/data/sst_valid_base"
RAW_DATA_DIR="/u/wenwang/data/sst_valid_base_detrend"

# ==============================================================================
# 2. ENVIRONMENT SETUP
# ==============================================================================
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}

echo "================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Allocated Node: $SLURMD_NODENAME"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Target Model: ${MODEL_FILE}"
echo "================================================================"

module purge
module load rocm/7.0
module load python-waterboa/2025.06
source ~/rocm_env/bin/activate  

echo "Python Environment Activated. Checking AMD ROCm GPU Status:"
rocm-smi || echo "rocm-smi not available, moving on."

# ==============================================================================
# 3. SCRATCH SPACE I/O HANDLING
# ==============================================================================
SCRATCH_DIRECTORY=/ptmp/${USER}/${SLURM_JOB_ID}
mkdir -p "${SCRATCH_DIRECTORY}"
echo "Staging files to scratch directory: ${SCRATCH_DIRECTORY}"

# Copy core python scripts
cp "${SLURM_SUBMIT_DIR}/${MODEL_FILE}.py"        "${SCRATCH_DIRECTORY}/"
cp -r "${SLURM_SUBMIT_DIR}/core/"                "${SCRATCH_DIRECTORY}/"
cp -r "${SLURM_SUBMIT_DIR}/utils/"               "${SCRATCH_DIRECTORY}/"
cp "${SLURM_SUBMIT_DIR}/extract_ablation.py" "${SCRATCH_DIRECTORY}/"
cp "${SLURM_SUBMIT_DIR}/orders.csv" "${SCRATCH_DIRECTORY}/"

# Safely copy ONLY the required CSV file instead of the whole data folder
mkdir -p "${SCRATCH_DIRECTORY}/data"
# cp "${SLURM_SUBMIT_DIR}/data/params_posteriors_6p_v1.csv" "${SCRATCH_DIRECTORY}/data/"

cd "${SCRATCH_DIRECTORY}"

# ==============================================================================
# 4. EXECUTE THE END-TO-END PIPELINE
# ==============================================================================
JOB_START_TIME=$(date +%s)

echo ">>> STEP 1: Simulate Dataset"
srun python3 -u ${MODEL_FILE}.py --stage simulate \
    --n_sims ${N_SIMS} --grid_points ${GRID_POINTS}

echo ">>> STEP 2: Training 4 Ablation Models"
srun python3 -u ${MODEL_FILE}.py --stage train --epochs ${EPOCHS} --batch_size ${BATCH_SIZE}
srun python3 -u ${MODEL_FILE}.py --stage train --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --no_aux
srun python3 -u ${MODEL_FILE}.py --stage train --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --no_mask
srun python3 -u ${MODEL_FILE}.py --stage train --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --no_mask --no_aux

echo ">>> STEP 3: Extracting Ablation Features (Embeddings) for 20 Agents"
srun python3 -u extract_ablation.py

echo ">>> STEP 4: Running Recovery (Parameter Inference) for the SAME 20 Agents"
srun python3 -u ${MODEL_FILE}.py --stage recover --K ${REC_K} --num_post ${REC_NUM_POST}
srun python3 -u ${MODEL_FILE}.py --stage recover --K ${REC_K} --num_post ${REC_NUM_POST} --no_aux
srun python3 -u ${MODEL_FILE}.py --stage recover --K ${REC_K} --num_post ${REC_NUM_POST} --no_mask
srun python3 -u ${MODEL_FILE}.py --stage recover --K ${REC_K} --num_post ${REC_NUM_POST} --no_mask --no_aux

echo ">>> STEP 5: Running Inference on Real Data (3000 subjects)"
srun python3 -u ${MODEL_FILE}.py --stage inference --sst_folder ${RAW_DATA_DIR} --num_post ${REC_NUM_POST}
srun python3 -u ${MODEL_FILE}.py --stage inference --sst_folder ${RAW_DATA_DIR} --num_post ${REC_NUM_POST} --no_aux
srun python3 -u ${MODEL_FILE}.py --stage inference --sst_folder ${RAW_DATA_DIR} --num_post ${REC_NUM_POST} --no_mask
srun python3 -u ${MODEL_FILE}.py --stage inference --sst_folder ${RAW_DATA_DIR} --num_post ${REC_NUM_POST} --no_mask --no_aux

# ==============================================================================
# 5. RETRIEVE RESULTS
# ==============================================================================
JOB_END_TIME=$(date +%s)
echo -e "\n================================================================"
echo ">>> Copying results back to permanent storage..."
echo "================================================================"

FINAL_OUT_DIR="${SLURM_SUBMIT_DIR}/outputs_run_${SLURM_JOB_ID}_${MODEL_FILE}"
mkdir -p "${FINAL_OUT_DIR}"

if [ -d "outputs/" ]; then
    cp -r outputs/* "${FINAL_OUT_DIR}/"
    echo "Results successfully copied to: ${FINAL_OUT_DIR}"
else
    echo "WARNING: Expected output directory 'outputs/' not found!"
    echo "Please inspect scratch directory manually: ${SCRATCH_DIRECTORY}"
fi

total_duration=$((JOB_END_TIME - JOB_START_TIME))
echo "================================================================"
echo "Job Completed Successfully."
echo "Total Runtime: $(($total_duration / 3600)) hrs $((($total_duration % 3600) / 60)) min $(($total_duration % 60)) sec."
echo "================================================================"
exit 0