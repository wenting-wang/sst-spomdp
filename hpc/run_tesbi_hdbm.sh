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
# 1A. TEST MODE CONFIGURATION (Uncomment to use for quick sanity checks)
# ==============================================================================
# N_SIMS=100
# GRID_POINTS=10
# EPOCHS=2
# BATCH_SIZE=32
# REC_K=5
# REC_NUM_POST=100

# ==============================================================================
# 1B. PRODUCTION MODE CONFIGURATION (Uncomment to use for actual run)
# ==============================================================================
N_SIMS=20000             
GRID_POINTS=21
EPOCHS=1000               
BATCH_SIZE=128
REC_K=100
REC_NUM_POST=1000

# ==============================================================================
# 2. ENVIRONMENT SETUP
# ==============================================================================
MODEL_FILE="tesbi_hdbm_3p_v1"

export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}

echo "================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Allocated Node: $SLURMD_NODENAME"
echo "Target Model: ${MODEL_FILE}"
echo "Mode: N_SIMS=${N_SIMS}, EPOCHS=${EPOCHS}, REC_K=${REC_K}"
echo "================================================================"

module purge
module load rocm/7.0
module load python-waterboa/2025.06
source ~/rocm_env/bin/activate  

# ==============================================================================
# 3. SCRATCH SPACE I/O HANDLING
# ==============================================================================
SCRATCH_DIRECTORY=/ptmp/${USER}/${SLURM_JOB_ID}
mkdir -p "${SCRATCH_DIRECTORY}"
echo "Staging files to scratch directory: ${SCRATCH_DIRECTORY}"

cp "${SLURM_SUBMIT_DIR}/${MODEL_FILE}.py"        "${SCRATCH_DIRECTORY}/"
cp -r "${SLURM_SUBMIT_DIR}/core/"                "${SCRATCH_DIRECTORY}/"
cp -r "${SLURM_SUBMIT_DIR}/data/"                "${SCRATCH_DIRECTORY}/"

cd "${SCRATCH_DIRECTORY}"

# ==============================================================================
# 4. EXECUTE THE END-TO-END PIPELINE (STAGE: ALL)
# ==============================================================================
JOB_START_TIME=$(date +%s)
echo -e "\n================================================================"
echo ">>> RUNNING STAGE: ALL (Simulate -> Train -> Recover) at $(date)"
echo "================================================================"

srun python3 -u ${MODEL_FILE}.py \
    --stage all \
    --n_sims ${N_SIMS} \
    --grid_points ${GRID_POINTS} \
    --epochs ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --K ${REC_K} \
    --num_post ${REC_NUM_POST}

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
fi

total_duration=$((JOB_END_TIME - JOB_START_TIME))
echo "Job Completed Successfully."
echo "Total Runtime: $(($total_duration / 3600)) hrs $((($total_duration % 3600) / 60)) min $(($total_duration % 60)) sec."
exit 0