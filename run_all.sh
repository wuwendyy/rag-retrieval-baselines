#!/bin/bash
#SBATCH --job-name=rag
#SBATCH --partition=general
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --gres=gpu:A100_80GB:1
#SBATCH --output=/data/user_data/wendywu2/logs/hw6/rag-%j.out
#SBATCH --error=/data/user_data/wendywu2/logs/hw6/rag-%j.err
#SBATCH --mail-type=END
#SBATCH --mail-user=wendywu2@andrew.cmu.edu

source /data/user_data/wendywu2/11697-hw6-wendywu2/.venv/bin/activate

export OPENAI_API_KEY=""
export OPENAI_BASE_URL=""

export AWS_ACCESS_KEY_ID="" 
export AWS_SECRET_ACCESS_KEY=""

cd /data/user_data/wendywu2/11697-hw6-wendywu2/701/rag-retrieval-baselines

# Make sure error output directory exists
mkdir -p outputs/errors

echo "========================================="
echo " Running DEV split evaluations"
echo "========================================="

echo ""
echo "--- BM25 (dev) ---"
python main_retrieval.py \
  --method bm25 \
  --data data/processed/clean_squad2_dev.json \
  --error_file outputs/errors/dev_bm25_errors.csv

echo ""
echo "--- DENSE (dev) ---"
python main_retrieval.py \
  --method dense \
  --multi_dense \
  --data data/processed/clean_squad2_dev.json \
  --error_file outputs/errors/dev_dense_errors.csv


echo ""
echo "--- HYBRID (dev) ---"
python main_retrieval.py \
  --method hybrid \
  --multi_dense \
  --data data/processed/clean_squad2_dev.json \
  --error_file outputs/errors/dev_hybrid_errors.csv


# echo ""
# echo "========================================="
# echo " Running TRAIN split evaluations"
# echo "========================================="

# echo ""
# echo "--- BM25 (train) ---"
# python main_retrieval.py \
#   --method bm25 \
#   --data data/processed/clean_squad2_train.json \
#   --error_file outputs/errors/train_bm25_errors.csv

# echo ""
# echo "--- DENSE (train) ---"
# python main_retrieval.py \
#   --method dense \
#   --data data/processed/clean_squad2_train.json \
#   --error_file outputs/errors/train_dense_errors.csv

# echo ""
# echo "--- HYBRID (train) ---"
# python main_retrieval.py \
#   --method hybrid \
#   --data data/processed/clean_squad2_train.json \
#   --error_file outputs/errors/train_hybrid_errors.csv

echo ""
echo "========================================="
echo "         DONE RUNNING ALL EXPERIMENTS"
echo "========================================="
