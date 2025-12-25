#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
# export EMERGENCY_CKPT_TIMEOUT_SECONDS=20
# export CRASH_ITER=21
# export CRASH_RANK=0

GPUS_PER_NODE=8
# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=6000
NUM_NODES=1
NODE_RANK=0
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))
TOKENIZER_MODEL=/data/gongqiwei/tokenizer/DeepSeek-R1-Distill-Qwen-7B
#CHECKPOINT_PATH=/home/gongqiwei/workspace/Megatron-LM/ckpt/save/20251117_100834 #<Specify path>
CHECKPOINT_PATH=$1 #<Specify path>
TENSORBOARD_LOGS_PATH=/home/luxin/logs
DATA_PATH=/data/gongqiwei/data/oscar_data_text_document
SAVE_PATH=/home/luxin/save

# Distributed args
TP=1
PP=2
CP=1
EP=2


DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
   #--monitor-interval 3600
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size ${TP}
    --pipeline-model-parallel-size ${PP}
    --context-parallel-size ${CP}
    --expert-tensor-parallel-size 1
    --expert-model-parallel-size ${EP}
    --optimizer dist_muon
    --num-distributed-muon-instances 2
    # --use-distributed-optimizer
    # --num-distributed-optimizer-instances 2
)

GPT_MODEL_ARGS=(
    --num-layers 2
    --hidden-size 4096 
    --num-attention-heads 32 
    --seq-length 4096 
    --max-position-embeddings 4096 
    # MOE
    --num-experts 16
    --moe-layer-freq "([0]*0+[1]*2)"
    --moe-ffn-hidden-size 768
    --moe-shared-expert-intermediate-size 768
    --moe-router-load-balancing-type seq_aux_loss
    --moe-router-topk 4
    --moe-router-pre-softmax
    --moe-grouped-gemm
    --moe-router-group-topk 1
    --moe-router-num-groups 1
    --moe-router-topk-scaling-factor 2.5
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias 
    --moe-router-dtype fp32
    # --moe-enable-deepep
    --moe-token-dispatcher-type flex
)

TRAINING_ARGS=(
    --micro-batch-size 1 
    --global-batch-size 8
    # --rampup-batch-size 0 0 0
    --train-iters 50
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    --lr 6.0e-5 
    --lr-decay-style cosine 
    --min-lr 6.0e-6
    --lr-warmup-fraction .001 
    --lr-decay-iters 430000 
)


DATA_ARGS=(
    #--data-path $DATA_PATH 
    #--vocab-file $VOCAB_FILE 
    #--merge-file $MERGE_FILE 
    #--split 949,50,1
)
#
# DATA_ARGS=" \
#        --data-path ${DATA_PATH} \
#        --split 949,50,1 \
#        --seq-length 4096 \
#        --num-workers 0 \
#        --tokenizer-type Llama2Tokenizer \
#        --tokenizer-model ${TOKENIZER_MODEL} \
#        --data-cache-path ./data_cache/llama2-7b_pretrain_WS2_TP2_PP1/ \
#      "
EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 200
    --eval-interval 1000 
    --save $SAVE_PATH 
    --load $CHECKPOINT_PATH 
    --eval-iters 10
    --tensorboard-dir $TENSORBOARD_LOGS_PATH 
)

LLAMA2_ARGS=(
    --tokenizer-type HuggingFaceTokenizer 
    --tokenizer-model ${TOKENIZER_MODEL} 
    # --exit-on-missing-checkpoint  
    # --use-checkpoint-args  
    #--finetune
    #--no-load-optim  
    #--no-load-rng  
    --untie-embeddings-and-output-weights  
    --use-rotary-position-embeddings  
    --normalization RMSNorm  
    --no-position-embedding  
    --no-masked-softmax-fusion  
    --attention-softmax-in-fp32
    --no-persist-layer-norm
    --use-legacy-models
)

python -m megatron_ark.torchrun ${DISTRIBUTED_ARGS[@]} --no-python python pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${LLAMA2_ARGS[@]} \
    --mock-data \
    --seed 22 \
    --ckpt-format torch  \
    --transformer-impl local
