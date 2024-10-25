# target model
Vicuna_PATH='lmsys/vicuna-7b-v1.3'
# Vicuna_PATH="/group/modelzoo/sequence_learning/weights/nlp-pretrained-model/llama-2-7b-chat_pretrained_pytorch"
# Vicuna_PATH="/group/ossdphi_algo_scratch_02/zhuangl/tmp_zihaoan/logs_no_prompt/model/Qwen1.5-7B-Chat"

# draft model
# Eagle_PATH='yuhuili/EAGLE-llama2-chat-7B'
Amphista_PATH='/group/ossdphi_algo_scratch_08/xinlyang/Amphista/test_medusa_mlp_vicuna-7b-v1.3_amphista_4_layers_4_1auto_1234mlp_onlylora256lm-gap-7B'
# Medusa_PATH='/group/ossdphi_algo_scratch_04/zepingl/work/Amphista/Medusa/Amphista_chinese_QWen_full_rank_epoch05_0805_medusa_mlp_Qwen1.5-7B-Chat_amphista_4_layers_4' # medusa-1, the base_model is replaced by vicuna-1.5, only use medusa_head
# Drafter_PATH='double7/vicuna-68m'

MODEL_NAME=baseline
TEMP=0.0
GPU_DEVICES='1'


bench_NAME="spec_bench"
torch_dtype="bfloat16" # ["float32", "float64", "float16", "bfloat16"]

# CUDA_VISIBLE_DEVICES=${GPU_DEVICES} python -m inference.evaluation.inference_amphista --model-path $Amphista_PATH --base-model $Vicuna_PATH --model-id ${MODEL_NAME}-A100-${torch_dtype} --bench-name $bench_NAME --temperature $TEMP --dtype $torch_dtype
CUDA_VISIBLE_DEVICES=${GPU_DEVICES} python -m inference.evaluation.inference_baseline --model-path $Vicuna_PATH --model-id ${MODEL_NAME}-A100-${torch_dtype} --bench-name $bench_NAME --temperature $TEMP --dtype $torch_dtype


