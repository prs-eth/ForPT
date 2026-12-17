#!/bin/sh

cd $(dirname $(dirname "$0")) || exit
ROOT_DIR=$(pwd)
PYTHON=python

TRAIN_CODE=train.py

DATASET="None"
CONFIG="None"
EXP_NAME=debug
WEIGHT="None"
RESUME=false
NUM_GPU=None
NUM_MACHINE=1
DIST_URL="auto"


while getopts "p:d:c:n:w:g:m:r:" opt; do
  case $opt in
    p)
      PYTHON=$OPTARG
      ;;
    d)
      DATASET=$OPTARG
      ;;
    c)
      CONFIG=$OPTARG
      ;;
    n)
      EXP_NAME=$OPTARG
      ;;
    w)
      WEIGHT=$OPTARG
      ;;
    r)
      RESUME=$OPTARG
      ;;
    g)
      NUM_GPU=$OPTARG
      ;;
    m)
      NUM_MACHINE=$OPTARG
      ;;
    \?)
      echo "Invalid option: -$OPTARG"
      ;;
  esac
done

if [ "${DATASET}" = 'None' ]
then
  echo "Please set the config folder with -d, e.g. -d 01_forinstancev2_sem"
  exit 1
fi

if [ "${NUM_GPU}" = 'None' ]
then
  NUM_GPU=`$PYTHON -c 'import torch; print(torch.cuda.device_count())'`
fi

echo "Experiment name: $EXP_NAME"
echo "Python interpreter dir: $PYTHON"
echo "Dataset: $DATASET"
echo "Config: $CONFIG"
echo "GPU Num: $NUM_GPU"
echo "Machine Num: $NUM_MACHINE"

# Multi-node runs need the address of the first node; a single node uses "auto".
if [ -n "$SLURM_NODELIST" ] && [ "$NUM_MACHINE" -gt 1 ]; then
  MASTER_HOSTNAME=$(scontrol show hostname "$SLURM_NODELIST" | head -n 1)
  MASTER_ADDR=$(getent hosts "$MASTER_HOSTNAME" | awk '{ print $1 }')
  MASTER_PORT=$((10000 + 0x$(echo -n "${DATASET}/${EXP_NAME}" | md5sum | cut -c 1-4 | awk '{print $1}') % 20000))
  DIST_URL=tcp://$MASTER_ADDR:$MASTER_PORT
fi

echo "Dist URL: $DIST_URL"

# A new run is saved to ${EXP_DIR}_<time>. To resume it, pass that name with
# its time suffix, e.g. -n semseg-forpt-ft-p100_2026-01-01-12-00-00 -r true.
EXP_DIR=exp/${DATASET}/${EXP_NAME}
CONFIG_DIR=configs/${DATASET}/${CONFIG}.py

if [ "${RESUME}" = true ]
then
  if [ ! -f "${EXP_DIR}/model/model_last.pth" ]
  then
    echo "Cannot resume: ${EXP_DIR}/model/model_last.pth not found"
    exit 1
  fi
  echo "Resuming run in: $ROOT_DIR/$EXP_DIR"
  CONFIG_DIR=${EXP_DIR}/config.py
  WEIGHT=${EXP_DIR}/model/model_last.pth
else
  echo "Experiment dir: $ROOT_DIR/${EXP_DIR}_<time>"
fi

echo "Loading config in:" $CONFIG_DIR
export PYTHONPATH=.


echo " =========> RUN TASK <========="

if [ "${WEIGHT}" = "None" ]
then
    $PYTHON tools/$TRAIN_CODE \
    --config-file "$CONFIG_DIR" \
    --num-gpus "$NUM_GPU" \
    --num-machines "$NUM_MACHINE" \
    --machine-rank ${SLURM_NODEID:-0} \
    --dist-url ${DIST_URL} \
    --options save_path="$EXP_DIR"
else
    $PYTHON tools/$TRAIN_CODE \
    --config-file "$CONFIG_DIR" \
    --num-gpus "$NUM_GPU" \
    --num-machines "$NUM_MACHINE" \
    --machine-rank ${SLURM_NODEID:-0} \
    --dist-url ${DIST_URL} \
    --options save_path="$EXP_DIR" resume="$RESUME" weight="$WEIGHT"
fi
