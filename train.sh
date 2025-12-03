# train the detector
CUDA_VISIBLE_DEVICES=1,2,3,5 torchrun --nproc_per_node=4 training_stage_one.py --config configs/train_configs/qwen2vl-no-gist.json
# test TTIM
#python test_stage.py --config configs/eval_configs/I-FSJ/llama2-7b-chat-0.json