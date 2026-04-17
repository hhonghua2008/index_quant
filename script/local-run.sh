#!/bin/bash
#-*- coding:utf-8 -*-


if [ $# -lt 1 ]; then
    echo "Usage {ba)sh $0 <--config-that-atom-supports>"
    echo "Example: (ba)sh $0 --config your_config.yaml"
    exit -1
fi

function rand(){
    min=$1
    max=$(($2-$min+1))
    num=$(($RANDOM+10000000000))
    echo $(($num%$max+$min))
}

export HOME=/scratch/$USER
export PATH=/opt/anaconda3/bin:/$HOME/.local/bin:$PATH


export gpus=1
export RANK=0
export WORLD_SIZE=1
export MASTER_PORT=$(rand 5000 65000)
export MASTER_ADDR=localhost
export NVIDIA_VISABLE_DEVICES=1




#python -m torch.distributed.launch --nproc_per_node=1 \
#python main_atom.py --launch-mode --cluster=Local --local_rank=0 --runner=Simple --master-port=$MASTER_PORT $*
python main_atom.py --launch-mode --cluster=Local --local_rank=0 --runner=General --master-port=$MASTER_PORT $*
