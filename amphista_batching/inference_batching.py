"""Generate answers with local models.

Usage:
python3 gen_model_answer.py --model-path lmsys/fastchat-t5-3b-v1.0 --model-id fastchat-t5-3b-v1.0
"""
import argparse
from evaluation.eval import run_eval, reorg_answer_file
from fastchat.utils import str_to_torch_dtype
from fastchat.model import get_conversation_template
from model.amphista.utils_amphista import *
from model.amphista.amphista import AmphistaModel
from model.amphista.kv_cache_amphista import initialize_past_key_values
from model.amphista.amphista_choices import *

def amphista_forward(input_ids, attention_mask, model, tokenizer, max_new_tokens, amphista_choices=None, temperature=0.0, posterior_threshold=0.09, posterior_alpha=0.3, max_steps=512, top_p=0.8, sampling='typical'):
   
    batch_size = input_ids.shape[0]
    valid_length = attention_mask.sum(dim=1)
    # assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
    # Avoid modifying the input_ids in-place
    input_ids = input_ids.clone()
    accept_length_list = []

    # Cache medusa buffers (the fixed patterns for tree attention)
    if hasattr(model, "amphista_choices") and model.amphista_choices == amphista_choices:
        # Load the cached medusa buffer
        medusa_buffers = model.medusa_buffers
    else:
        # Initialize the medusa buffer
        medusa_buffers = generate_medusa_buffers(
            amphista_choices, device=model.base_model.device
        )
    model.medusa_buffers = medusa_buffers
    model.amphista_choices = amphista_choices

    # Initialize the past key and value states
    if hasattr(model, "past_key_values"):
        past_key_values = model.past_key_values
        past_key_values_data = model.past_key_values_data
        current_length_data = model.current_length_data
        # Reset the past key and value states, including 
        current_length_data.zero_()
    else:
        (
            past_key_values,
            past_key_values_data,
            current_length_data,
        ) = initialize_past_key_values(model.base_model)
        model.past_key_values = past_key_values
        model.past_key_values_data = past_key_values_data
        model.current_length_data = current_length_data

    # input_len = input_ids.shape[1]
    input_len = torch.sum(input_ids != tokenizer.pad_token_id, dim = 1) # (bs)记录每个输入句子的初始长度
    cur_length = input_len
    reset_medusa_mode(model)
    medusa_logits, logits = initialize_medusa(
            input_ids, model, medusa_buffers["medusa_attn_mask"], past_key_values
    )
    new_token = 0
    
    for idx in range(max_steps): # idx: new decoding steps
        candidates, tree_candidates = generate_candidates(
                medusa_logits,
                logits,
                medusa_buffers["tree_indices"],
                medusa_buffers["retrieve_indices"],
                temperature=temperature,
                posterior_alpha=posterior_alpha,
                posterior_threshold=posterior_threshold,
                top_p=top_p,
                sampling=sampling
            )
        logits, hidden_states = tree_decoding(
                model,
                tree_candidates,
                past_key_values,
                medusa_buffers["medusa_position_ids"],
                input_ids,
                medusa_buffers["retrieve_indices"],
            )
        best_candidate, accept_length = evaluate_posterior(
                logits, candidates, temperature, posterior_threshold, posterior_alpha, top_p=top_p, sampling=sampling
            )
        input_ids, logits, medusa_logits, new_token = update_inference_inputs(
                input_ids,
                candidates,
                best_candidate,
                accept_length,
                medusa_buffers["retrieve_indices"],
                hidden_states,
                logits,
                # medusa_logits,
                new_token,
                past_key_values_data,
                current_length_data,
                model,
                past_key_values,
                tokenizer
            )
        accept_length_tree = input_ids.shape[1] - cur_length
        cur_length = accept_length_tree + cur_length
        accept_length_list.append(accept_length_tree)
        if tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
            break
        if new_token > max_new_tokens:
            break
    return input_ids, new_token, idx, accept_length_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="The path to the weights. This can be a local folder or a Hugging Face repo ID.",
    )
    parser.add_argument("--base-model", type=str, default=None, help="Base model name or path.")
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument(
        "--load-in-8bit", action="store_true", help="Use 8-bit quantization"
    )
    parser.add_argument(
        "--load-in-4bit", action="store_true", help="Use 4-bit quantization"
    )
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="The name of the benchmark question set.",
    )
    parser.add_argument(
        "--question-begin",
        type=int,
        help="A debug option. The begin index of questions.",
    )
    parser.add_argument(
        "--question-end", type=int, help="A debug option. The end index of questions."
    )
    parser.add_argument("--answer-file", type=str, help="The output answer file.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="How many completion choices to generate.",
    )
    parser.add_argument(
        "--num-gpus-per-model",
        type=int,
        default=1,
        help="The number of GPUs per model.",
    )
    parser.add_argument(
        "--num-gpus-total", type=int, default=1, help="The total number of GPUs."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="The temperature for medusa sampling.",
    )
    parser.add_argument(
        "--posterior-threshold",
        type=float,
        default=0.09,
        help="The posterior threshold for medusa sampling.",
    )
    parser.add_argument(
        "--posterior-alpha",
        type=float,
        default=0.3,
        help="The posterior alpha for medusa sampling.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.8,
        help="The top_p for medusa sampling.",
    )
    parser.add_argument(
        "--sampling",
        type=str,
        default="typical",
        help="The method for medusa sampling.",
    )

    parser.add_argument(
        "--amphista-choices",
        type=str,
        default="mc_sim_7b_63",
        help="The medusa choices for medusa sampling.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "float64", "float16", "bfloat16"],
        help="Override the default dtype. If not set, it will use float16 on GPU.",
    )

    args = parser.parse_args()

    args.model_id = args.model_id+"-temperature-"+str(args.temperature)
    args.amphista_choices = eval(args.amphista_choices)

    question_file = f"data/{args.bench_name}/question.jsonl"
    if args.answer_file:
        answer_file = args.answer_file
    else:
        answer_file = f"data/{args.bench_name}/model_answer_A100/{args.model_id}.jsonl"

    print(f"Output to {answer_file}")


    num_heads = 4
    model = AmphistaModel.from_pretrained(
        args.model_path,
        args.base_model,
        amphista_num_heads=num_heads,
        torch_dtype=str_to_torch_dtype(args.dtype),
        low_cpu_mem_usage=True,
        device_map="cuda"
    )
    tokenizer = model.get_tokenizer()
    your_message = ["请介绍超威半导体公司", "1 + 1等于几？"]
    prompts = []
    use_vicuna=True
    if use_vicuna:
        for message in your_message:
            conv = get_conversation_template("qwen") # llama-2-chat and vicuna will tokenize " "; llama-2-chat begin with '[INST] '
            conv.append_message(conv.roles[0], message)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            prompts.append(prompt)
    
    inputs = tokenizer([prompts], return_tensors="pt").to("cuda")
    input_ids = inputs['input_ids'].to(model.base_model.device)
    attention_mask = inputs['attention_mask'].to(model.base_model.device)
    model.eval()
    output_ids = amphista_forward(input_ids,attention_mask,model,tokenizer,256,args.amphista_choices)[0]
    output_ids = output_ids[0][len(inputs.input_ids[0]):]
    output = tokenizer.batch_decode(
                output_ids,
                spaces_between_special_tokens=False,
            )
    print(output)

    # run_eval(
    #     model=model,
    #     tokenizer=tokenizer,
    #     forward_func=amphista_forward,
    #     model_id=args.model_id,
    #     question_file=question_file,
    #     question_begin=args.question_begin,
    #     question_end=args.question_end,
    #     answer_file=answer_file,
    #     max_new_tokens=args.max_new_tokens,
    #     num_choices=args.num_choices,
    #     num_gpus_per_model=args.num_gpus_per_model,
    #     num_gpus_total=args.num_gpus_total,
    #     amphista_choices=args.amphista_choices,
    #     max_steps=args.max_steps,
    #     temperature=args.temperature,
    #     posterior_threshold=args.posterior_threshold,
    #     posterior_alpha=args.posterior_alpha,
    #     top_p=args.top_p,
    #     sampling=args.sampling

    # )

    # reorg_answer_file(answer_file)