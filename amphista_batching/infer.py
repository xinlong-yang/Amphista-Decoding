"""Generate answers with local models.

Usage:
python3 gen_model_answer.py --model-path lmsys/fastchat-t5-3b-v1.0 --model-id fastchat-t5-3b-v1.0
"""
import argparse
# from evaluation.eval import run_eval, reorg_answer_file
from fastchat.utils import str_to_torch_dtype
from fastchat.model import get_conversation_template
import copy
from utils_amphista import *
from amphista import AmphistaModel
from kv_cache_amphista import initialize_past_key_values
from amphista_choices import *
from transformers import AutoModelForCausalLM, AutoTokenizer

def amphista_forward(input_ids, attention_mask, model, tokenizer, max_new_tokens, amphista_choices=None, temperature=0.0, posterior_threshold=0.09, posterior_alpha=0.3, max_steps=512, top_p=0.8, sampling='typical'):
    batch_size = input_ids.shape[0]
    valid_length = attention_mask.sum(dim=1)
  
    # Avoid modifying the input_ids in-place
    input_ids = input_ids.clone()
    accept_length_list = []

    # Cache amphista buffers (the fixed patterns for tree attention)
    if hasattr(model, "amphista_choices") and model.amphista_choices == amphista_choices:
        # Load the cached amphista buffer
        amphista_buffers = model.amphista_buffers
    else:
        # Initialize the amphista buffer
        amphista_buffers = generate_amphista_buffers(
            amphista_choices, device=model.base_model.device
        )
    model.amphista_buffers = amphista_buffers
    model.amphista_choices = amphista_choices

    # Initialize the past key and value states
    # [Batching]
    if hasattr(model, "past_key_values") and batch_size == model.past_key_values_data.shape[1]:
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
        ) = initialize_past_key_values(model.base_model, batch_size=batch_size)
        model.past_key_values = past_key_values
        model.past_key_values_data = past_key_values_data
        model.current_length_data = current_length_data

    # input_len = input_ids.shape[1]
    # cur_length = len(input_ids)
    input_len = (input_ids != model.tokenizer.pad_token_id).sum(dim=1) # (bs)记录了batch中每个sequence的输入长度

    reset_amphista_mode(model)
    amphista_logits, logits = initialize_amphista(
            input_ids, model, amphista_buffers["amphista_attn_mask"], past_key_values, attention_mask, valid_length
    )
    new_token = 0
    if isinstance(input_len, int):
        ends = [input_len] * batch_size
    else:
        ends = copy.deepcopy(input_len) # 记录当前每个句子生成到哪里了，一开始就是初始化长度

    target_length = torch.ones(batch_size, dtype=torch.int, device=input_ids.device) * max_new_tokens
    
    all_finished = torch.all(target_length<=0)
    # for idx in range(max_steps):
    step = 0
    # decoded_texts = []
    eos_encountered = [False] * batch_size
    decoded_texts = dict()
    while not all_finished:
        candidates, tree_candidates = generate_candidates(
                amphista_logits,
                logits,
                amphista_buffers["tree_indices"],
                amphista_buffers["retrieve_indices"],
                temperature=temperature,
                posterior_alpha=posterior_alpha,
                posterior_threshold=posterior_threshold,
                top_p=top_p,
                sampling=sampling,
                valid_length=valid_length
            )
        
        logits, hidden_states = tree_decoding(
                model,
                tree_candidates,
                past_key_values,
                amphista_buffers["amphista_position_ids"],
                input_ids,
                amphista_buffers["retrieve_indices"],
                attention_mask
            )
        best_candidate, accept_length = evaluate_posterior(
                logits, candidates, temperature, posterior_threshold, posterior_alpha, top_p=top_p, sampling=sampling
            )
        input_ids, logits, amphista_logits, new_token, valid_length, attention_mask = update_inference_inputs(
                input_ids,
                candidates,
                best_candidate,
                accept_length,
                amphista_buffers["retrieve_indices"],
                hidden_states,
                logits,
                new_token,
                past_key_values_data,
                current_length_data,
                model,
                past_key_values,
                attention_mask
            )
        # accept_length_tree = len(input_ids) - cur_length
        # cur_length = accept_length_tree + cur_length
        # accept_length_list.append(accept_length_tree)
        # if tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
        #     break
        # if new_token > max_new_tokens:
        #     break
        # print(step , valid_length)
        step += 1
        target_length -= valid_length # different for each seq in batchin    
        all_finished = torch.all(target_length <= 0)
        
        for i in range(batch_size):
            if eos_encountered[i] == True:
                continue
            if isinstance(input_len, int):
                input_len_ = input_len
            else:
                input_len_ = input_len[i] # prompt length
            # 检查当前批次的文本是否包含结束符
            if model.tokenizer.eos_token_id in input_ids[i, input_len_:]:
                eos_encountered[i] = True # 如果有，则将其设置为eos
            else:
                ends[i] = len(input_ids[i])
            decoded_text = model.tokenizer.decode(
                    input_ids[i, input_len_:ends[i]], # 这一轮新生成的一些token
                    skip_special_tokens=True,
                    spaces_between_special_tokens=False,
                    clean_up_tokenization_spaces=True,
                )
            # decoded_texts.append(decoded_text)
            decoded_texts[i] = decoded_text
        # yield{"text": decoded_texts}
        
        if all(eos_encountered):
                break
    # return decoded_texts, input_ids, new_token, accept_length_list
    return decoded_texts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="The path to the weights. This can be a local folder or a Hugging Face repo ID.",
    )
    parser.add_argument("--base-model", type=str, default=None, help="Base model name or path.")
    parser.add_argument("--model-id", type=str, required=False)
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
        help="The temperature for amphista sampling.",
    )
    parser.add_argument(
        "--posterior-threshold",
        type=float,
        default=0.09,
        help="The posterior threshold for amphista sampling.",
    )
    parser.add_argument(
        "--posterior-alpha",
        type=float,
        default=0.3,
        help="The posterior alpha for amphista sampling.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.8,
        help="The top_p for amphista sampling.",
    )
    parser.add_argument(
        "--sampling",
        type=str,
        default="typical",
        help="The method for amphista sampling.",
    )

    parser.add_argument(
        "--amphista-choices",
        type=str,
        default="mc_sim_7b_63",
        help="The amphista choices for amphista sampling.",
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

    # model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=str_to_torch_dtype(args.dtype))
    # model = model.to("cuda")
    # tokenizer = AutoTokenizer.from_pretrained(args.base_model)

   

    your_message = ["Compose an engaging travel blog post about a recent trip to Hawaii, highlighting cultural experiences and must-see attractions.",   # "please tell me the answer of 1 + 1."
                   "please introduce AMD.",
                 "Write a piece of python code to compute the Fipolacci sequence",
                "How to use LoRA to fine-tuning LLM?",
                    "Describe a futuristic city where humans and AI coexist harmoniously.",
                    "Depict a space station on the edge of the galaxy, far from Earth.",
                    "UCLA and PKU, which is better?",
                    "Could you please tell me how to learn deeplearning?"]
                     # 46 is because system prompt
    use_vicuna=True
    prompts= []
    if use_vicuna:
        for i in range(len(your_message)):
            conv = get_conversation_template("vicuna") # llama-2-chat and vicuna will tokenize " "; llama-2-chat begin with '[INST] '
            conv.append_message(conv.roles[0], your_message[i])
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            prompts.append(prompt)

    encoded_text = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    input_ids = encoded_text["input_ids"].to("cuda")
    attention_mask = encoded_text["attention_mask"].to("cuda")

  
    

    # model.eval()
    import time
    start = time.time()
    o = amphista_forward(input_ids,attention_mask,model,tokenizer,512,args.amphista_choices)
    # o = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=512, do_sample=False)
    end = time.time()

    # # base model
    # generated_ids = [
    #     output_ids[len(input_id):] for input_id, output_ids in zip(input_ids, o)
    # ]
    # o = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    import json
    len_prompt = len(your_message)
    # with open("base_{}.json".format(len_prompt),'w') as f:
    #     json.dump(o,f) 
    print(o, "time: ", end - start)
   
    
 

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
