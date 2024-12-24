import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig
from .modeling_llama_kv import LlamaForCausalLM as KVLlamaForCausalLM
from .modeling_llama_kv import LlamaModel
from .utils_amphista import *
from .kv_cache_amphista import initialize_past_key_values
from .amphista_choices import mc_sim_7b_63
from transformers import AutoTokenizer
import os
from huggingface_hub import hf_hub_download
import math
from transformers import LlamaConfig
from typing import List, Optional, Tuple, Union
from copy import deepcopy
from transformers.activations import ACT2FN

class LlamaAttention(nn.Module):
    """
    LlamaAttention is a multi-headed attention module based on the 'Attention Is All You Need' paper.

    Args:
        config (LlamaConfig): Configuration for the attention module.

    Attributes:
        config (LlamaConfig): Configuration for the attention module.
        hidden_size (int): The size of the hidden layer.
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        num_key_value_heads (int): The number of key-value attention heads.
        num_key_value_groups (int): The number of key-value groups.
        pretraining_tp (int): The pretraining time periods.
        max_position_embeddings (int): The maximum position embeddings.

    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads 
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads 
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        # self.pretraining_tp = config.pretraining_tp
        self.pretraining_tp = 0  ## [Modified] - config.pretraining_tp

        self.max_position_embeddings = config.max_position_embeddings
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        
        # [ADD] position embedding, assuming using 4 amphista head
        self.position_embedding = torch.nn.Embedding(4, self.hidden_size)

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return (
            tensor.view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        # position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        # use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        
        bsz, q_len, _ = hidden_states.size()
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        pos_hidden_states = self.position_embedding(torch.tensor([0,1,2,3]).to(hidden_states.device)) # (4, dim)
        hidden_states = hidden_states + pos_hidden_states
        
        if self.pretraining_tp > 1:
            key_value_slicing = (
                self.num_key_value_heads * self.head_dim
            ) // self.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [
                F.linear(hidden_states, query_slices[i])
                for i in range(self.pretraining_tp)
            ]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [
                F.linear(hidden_states, key_slices[i])
                for i in range(self.pretraining_tp)
            ]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [
                F.linear(hidden_states, value_slices[i])
                for i in range(self.pretraining_tp)
            ]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)


        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]


        # [MODIFIED] Using KVCache mechanism for preallocated GPU memory optimization
        # past_key_value is utilized to leverage previously computed key and value states.
        # If past_key_value is available, reuse the states for k, v, and self_attention.
        if past_key_value is not None:
            key_states = past_key_value[0].cat(key_states, dim=2)
            value_states = past_key_value[1].cat(value_states, dim=2)
        # Reset past_key_value to avoid return past_key_value.
        past_key_value = None

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(self.head_dim)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        # if attention_mask is not None:
        #     if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
        #         raise ValueError(
        #             f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
        #         )
        #     attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.pretraining_tp > 1:
            attn_output = attn_output.split(
                self.hidden_size // self.pretraining_tp, dim=2
            )
            o_proj_slices = self.o_proj.weight.split(
                self.hidden_size // self.pretraining_tp, dim=1
            )
            attn_output = sum(
                [
                    F.linear(attn_output[i], o_proj_slices[i])
                    for i in range(self.pretraining_tp)
                ]
            )
        else:
            attn_output = self.o_proj(attn_output)

        attn_output = attn_output + residual
        attn_output = self.post_attention_layernorm(attn_output)
        return attn_output 
 


class LlamaRMSNorm(nn.Module):
    """
    LlamaRMSNorm is equivalent to T5LayerNorm.

    Args:
        hidden_size (int): The size of the hidden states.
        eps (float, optional): A small value to prevent division by zero. Default is 1e-6.
    """

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        """
        Apply LlamaRMSNorm to the input hidden states.

        Args:
            hidden_states (torch.Tensor): Input hidden states.

        Returns:
            torch.Tensor: The normalized and scaled hidden states.
        """
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
    
class LlamaMLP(nn.Module):
    """
    LlamaMLP is a multi-layer perceptron module used in the Llama model.

    Args:
        config: The configuration for the MLP.

    Attributes:
        pretraining_tp (int): The pretraining time periods.
        hidden_size (int): The size of the hidden layer.
        intermediate_size (int): The size of the intermediate layer.
        gate_proj (nn.Linear): The linear projection for gating.
        up_proj (nn.Linear): The linear projection for the up projection.
        down_proj (nn.Linear): The linear projection for the down projection.
        act_fn: The activation function.

    """

    def __init__(self, config):
        super().__init__()
        self.pretraining_tp = config.pretraining_tp
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        """
        Forward pass of the MLP.

        Args:
            x: Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        if self.pretraining_tp > 1:
            slice = self.intermediate_size // self.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [F.linear(x, gate_proj_slices[i]) for i in range(self.pretraining_tp)],
                dim=-1,
            )
            up_proj = torch.cat(
                [F.linear(x, up_proj_slices[i]) for i in range(self.pretraining_tp)],
                dim=-1,
            )

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=2)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i])
                for i in range(self.pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat key and value tensors n times along the specified dimension.

    Args:
        hidden_states (torch.Tensor): Input tensor with shape (batch, num_key_value_heads, seqlen, head_dim).
        n_rep (int): Number of times to repeat.

    Returns:
        torch.Tensor: Repeated tensor with shape (batch, num_key_value_heads * n_rep, seqlen, head_dim).
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)




    
class LlamaDecoderLayer(nn.Module):
    """
    LlamaDecoderLayer represents a single layer of the Llama decoder.

    Args:
        config (LlamaConfig): Configuration for the decoder layer.

    Attributes:
        hidden_size (int): The size of the hidden layer.
        self_attn (LlamaAttention): Multi-headed self-attention module.
        mlp (LlamaMLP): Multi-layer perceptron module.
        input_layernorm (LlamaRMSNorm): Layer normalization for input.
        post_attention_layernorm (LlamaRMSNorm): Layer normalization after self-attention.
    """

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config=config)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
    ) -> Tuple[
        torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]
    ]:
        """
        Forward pass for the LlamaDecoderLayer.

        Args:
            hidden_states (torch.FloatTensor): Input tensor of shape `(batch, seq_len, embed_dim)`.
            attention_mask (torch.FloatTensor, optional): Attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            position_ids (torch.LongTensor, optional): Positional IDs tensor.
            past_key_value (Tuple[torch.FloatTensor], optional): Cached past key and value projection states.
            output_attentions (bool, optional): Whether or not to return the attentions tensors of all attention layers.
            use_cache (bool, optional): If set to `True`, `past_key_values` key-value states are returned and can be
                used to speed up decoding.

        Returns:
            Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]: Tuple containing:
                - hidden_states (torch.FloatTensor): Output tensor.
                - self_attn_weights (Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]): Self-attention weights if
                  `output_attentions` is `True`.
                - present_key_value (Optional[Tuple[torch.FloatTensor]]): Cached key and value projection states if
                  `use_cache` is `True`.
        """

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states


        return hidden_states


class AmphistaConfig(PretrainedConfig):
    """
    Configuration class for amphista model.

    Args:
        amphista_num_heads (int, optional): Number of heads for the amphista layer. Default is 2.
        amphista_num_layers (int, optional): Number of amphista layers. Default is 1.
        base_model_name_or_path (str, optional): The name or path of the base model. Default is "lmsys/vicuna-7b-v1.3".
        **kwargs: Additional keyword arguments to be passed to the parent class constructor.
    """

    def __init__(
        self,
        amphista_num_heads=4,
        amphista_num_layers=1,
        base_model_name_or_path="lmsys/vicuna-7b-v1.3",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.amphista_num_heads = amphista_num_heads
        self.amphista_num_layers = amphista_num_layers
        self.base_model_name_or_path = base_model_name_or_path



class ResBlock(nn.Module):
    """
    A Residual Block module.

    This module performs a linear transformation followed by a SiLU activation,
    and then adds the result to the original input, creating a residual connection.

    Args:
        hidden_size (int): The size of the hidden layers in the block.
    """

    def __init__(self, hidden_size, num_condition=0):
        super().__init__()
        self.linear = nn.Linear(hidden_size * (num_condition + 1), hidden_size)
        torch.nn.init.zeros_(self.linear.weight)
        # Use SiLU activation to keep consistent with the Llama model
        self.act = nn.SiLU()

    def forward(self, x):
        """
        Forward pass of the ResBlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output after the residual connection and activation.
        """
        return x + self.act(self.linear(x))

class LoRA_head(nn.Module):
    """
    A Residual Block module.

    This module performs a linear transformation followed by a SiLU activation,
    and then adds the result to the original input, creating a residual connection.

    Args:
        hidden_size (int): The size of the hidden layers in the block.
    """

    def __init__(self, hidden_size, vocab_size, rank=256):
        super().__init__()
        # with bias is slightly better, default rank is 256
        self.linear_down = nn.Linear(hidden_size, rank)
        self.linear_up = nn.Linear(rank, vocab_size)

    def forward(self, x):
        """
        Forward pass of the ResBlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output after the residual connection and activation.
        """
        return self.linear_up(self.linear_down(x))
        

    
class AmphistaModel(nn.Module):
    """The amphista Language Model Head.

    This module creates a series of prediction heads (based on the 'amphista' parameter)
    on top of a given base model. Each head is composed of a sequence of residual blocks
    followed by a linear layer.
    """

    def __init__(
        self,
        base_model,
        amphista_num_heads=4,
        amphista_num_layers=1,
        base_model_name_or_path="lmsys/vicuna-7b-v1.3",
    ):
        """
        Args:
            base_model (nn.Module): The base language model to be used.
            amphista_num_heads (int, optional): Number of additional tokens to predict. Defaults to 3.
            amphista_num_layers (int, optional): Number of ResBlock layers for each amphista head. Defaults to 0.
        """
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.hidden_size = base_model.lm_head.weight.shape[-1]  
        self.vocab_size = base_model.lm_head.weight.shape[0]
        self.amphista = amphista_num_heads
        self.amphista_num_layers = [num + 1 for num in range(amphista_num_layers)] # different number of mlp layers for different drafting heads
        self.base_model_name_or_path = base_model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name_or_path)

        # Create a list of amphista heads (normal lm heads)
        # self.amphista_head = nn.ModuleList(
        #     [
        #         nn.Sequential(
        #             *([ResBlock(self.hidden_size)] * self.amphista_num_layers[i]),
        #             nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        #         )
        #         for i in range(amphista_num_heads)
        #     ]
        # )

        # [ADD] LoRA-heads
        self.amphista_head = nn.ModuleList(
            [
                nn.Sequential(
                    *([ResBlock(self.hidden_size)] * self.amphista_num_layers[i]),
                    LoRA_head(self.hidden_size, self.vocab_size)
                )
                for i in range(amphista_num_heads)
            ]
        )

        # [ADD] self-attention
        self.self_attention = LlamaAttention(base_model.config)


        # [ADD] approximation embedding
        approximation_config = deepcopy(self.config)
        approximation_config.num_hidden_layers = 1 # only one layer
        approximation_config._attn_implementation="eager"
        # [NOTE] should note that definition should be the same as traning when doing inference
        self.approximation_embeding = nn.ModuleList([LlamaModel(approximation_config), LlamaModel(approximation_config)])

        self.fc_first  = nn.Linear(self.config.hidden_size * 2, self.hidden_size)
        self.fc_second = nn.Linear(self.config.hidden_size * 2, self.hidden_size)

        # Ensure amphista_head's dtype and device align with the base_model
        self.amphista_head.to(self.base_model.dtype).to(self.base_model.device)
        self.self_attention.to(self.base_model.dtype).to(self.base_model.device)
        self.approximation_embeding.to(self.base_model.dtype).to(self.base_model.device)
        self.fc_first.to(self.base_model.dtype).to(self.base_model.device)
        self.fc_second.to(self.base_model.dtype).to(self.base_model.device)


        # using the LLM itself's lm_head to init (when using full lora head)
        # for i in range(amphista_num_heads):
        #     # Initialize the weights of each amphista_head using the base model's weights
        #     self.amphista_head[i][-1].weight.data[:] = base_model.lm_head.weight.data[:]

        # initiate adaptation layers from base model's last layer
        for i in range(len(self.approximation_embeding)):
            self.approximation_embeding[i].layers[0].load_state_dict(base_model.model.layers[-1].state_dict(), strict=False)
            self.approximation_embeding[i].norm.weight.data[:] = base_model.model.norm.weight.data[:]

    def get_tokenizer(self):
        """Get the tokenizer of the base model.

        Returns:
            Tokenizer: The tokenizer of the base model.
        """
        return self.tokenizer

    @classmethod
    def from_pretrained(
        cls,
        amphista_head_name_or_path,
        base_model=None,
        amphista_num_heads=None,
        **kwargs,
    ):
        """
        Args:
            amphista_head_name_or_path (str): Name or path of the amphista head to load.
            **kwargs: Additional keyword arguments for loading the base model.

        Returns:
            amphistaModel: A amphistaModel instance loaded from the given path.
        """
        amphista_config = AmphistaConfig.from_pretrained(amphista_head_name_or_path)
        if amphista_num_heads is not None:
            print("Overriding amphista_num_heads as:", amphista_num_heads)
            amphista_config.amphista_num_heads = amphista_num_heads
        if base_model is not None:
            print("Overriding base_model as:", base_model)
            amphista_config.base_model_name_or_path = base_model
            
        # loading different base model, each has its own modeling file
        base_model = KVLlamaForCausalLM.from_pretrained(
            amphista_config.base_model_name_or_path, **kwargs
        )

        # qwen2 base model
        # base_model = Qwen2ForCausalLM.from_pretrained(
        #     amphista_config.base_model_name_or_path, **kwargs
        # )
        
        
        model = cls(
            base_model,
            amphista_config.amphista_num_heads,
            amphista_config.amphista_num_layers,
            amphista_config.base_model_name_or_path,
        )
        # add amphista_head [TBD]
        amphista_head_path = os.path.join(amphista_head_name_or_path, "amphista_lm_head.pt")
        if os.path.exists(amphista_head_path):
            filename = amphista_head_path
        else:
            filename = hf_hub_download(amphista_head_name_or_path, "amphista_lm_head.pt")
        amphista_head_state_dict = torch.load(filename, map_location=base_model.device)
        model.amphista_head.load_state_dict(amphista_head_state_dict, strict=True)


        # add projection layers
        amphista_fc_first_path = os.path.join(amphista_head_name_or_path, "fc_first.pt")
        if os.path.exists(amphista_fc_first_path):
            filename = amphista_fc_first_path
        else:
            filename = hf_hub_download(amphista_head_name_or_path, "fc_first.pt")
        amphista_fc_first_dict = torch.load(filename, map_location=base_model.device)
        model.fc_first.load_state_dict(amphista_fc_first_dict, strict=True)

        amphista_fc_second_path = os.path.join(amphista_head_name_or_path, "fc_second.pt")
        if os.path.exists(amphista_fc_second_path):
            filename = amphista_fc_second_path
        else:
            filename = hf_hub_download(amphista_head_name_or_path, "fc_second.pt")
        amphista_fc_second_dict = torch.load(filename, map_location=base_model.device)
        model.fc_second.load_state_dict(amphista_fc_second_dict, strict=True)

        # add self-attention
        amphista_attention_path = os.path.join(amphista_head_name_or_path, "self_attention.pt")
        if os.path.exists(amphista_attention_path):
            filename = amphista_attention_path
        else:
            filename = hf_hub_download(amphista_head_name_or_path, "self_attention.pt")
        attention_state_dict = torch.load(filename, map_location=base_model.device)
        model.self_attention.load_state_dict(attention_state_dict, strict=True)

        # add approximation
        amphista_adaptation_path = os.path.join(amphista_head_name_or_path, "approximation_embeding.pt")
        if os.path.exists(amphista_adaptation_path):
            filename = amphista_adaptation_path
        else:
            filename = hf_hub_download(amphista_head_name_or_path, "approximation_embeding.pt")
        adaptation_state_dict = torch.load(filename, map_location=base_model.device)
        model.approximation_embeding.load_state_dict(adaptation_state_dict, strict=False)

        return model


    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        past_key_values=None,
        output_orig=False,
        position_ids=None,
        amphista_forward=True,
        init=False,
        **kwargs
    ):
        """Forward pass of the amphistaModel.

        Args:
            input_ids (torch.Tensor, optional): Input token IDs.
            attention_mask (torch.Tensor, optional): Attention mask.
            labels (torch.Tensor, optional): Ground truth labels for loss computation.
            past_key_values (tuple, optional): Tuple containing past key and value states for attention.
            output_orig (bool, optional): Whether to also output predictions from the original LM head.
            position_ids (torch.Tensor, optional): Position IDs.

        Returns:
            torch.Tensor: A tensor containing predictions from all amphista heads.
            (Optional) Original predictions from the base model's LM head.
        """
        if not amphista_forward:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                **kwargs,
            )
        with torch.inference_mode():
            # Pass input through the base model
            outputs = self.base_model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                output_hidden_states=False, # for first layer hidden states
            )
            if output_orig:
                orig = self.base_model.lm_head(outputs[0])
        # Clone the output hidden states
        hidden_states = outputs[0].clone()
        if init == True:
            # sample t + 1 token
            token = torch.argmax(orig[:, -1,:], dim=1,keepdim=True)
            input_ids = torch.cat((input_ids, token.to(input_ids.device)), dim=1)[:,1:] # shift tokens
            input_emds = self.base_model.model.embed_tokens(input_ids) # using base model to embed tokens
            self_hidden_states = []

            # Multi-GPUs if inference on multi-gpus, uncomment below lines to make it work
            # hidden_states = hidden_states.to(self.approximation_embeding[0].layers[0].self_attn.q_proj.weight.device)
            # input_emds = input_emds.to(hidden_states.device)
            # orig = orig.to(hidden_states.device)

            hidden_states = self.fc_first(torch.cat([input_emds, hidden_states],dim=-1)) # concat [shift token, hidden states]
            hidden_states_12 = self.approximation_embeding[0](
                    inputs_embeds=hidden_states,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values[-2:-1], # adaptation layer need kv cache, we have preallocated for it
                    position_ids=position_ids
            )[0]
            hidden_states = self.fc_second(torch.cat([input_emds, hidden_states_12],dim=-1))
            hidden_states_34 = self.approximation_embeding[1](
                    inputs_embeds=hidden_states,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values[-1:],
                    position_ids=position_ids
            )[0]
            
            for i in range(self.amphista):
                if i < self.amphista / 2:
                    self_hidden_states.append(self.amphista_head[i][0](hidden_states_12[:,-1]))
                else:
                    self_hidden_states.append(self.amphista_head[i][0](hidden_states_34[:,-1]))
           

            self_hidden_states = torch.stack(self_hidden_states, dim=1)
            self_hidden_states = self.self_attention(self_hidden_states) # (bs, 4, dim), auto-embedding layer
            
            amphista_logits = []
            for i in range(self.amphista):
                # lora-like lm head
                amphista_logits.append(self.amphista_head[i][-1](self_hidden_states[:,i]))

            if output_orig:
                return torch.stack(amphista_logits, dim=0), outputs, orig
            return torch.stack(amphista_logits, dim=0)
        else:
            if self.training:
                bs,seqlen,dim = hidden_states.shape
                token = torch.argmax(orig[:, -1,:],dim=1, keepdim=True)
                # here using the LLM's lm_head to sample a token and concat to input ids, shift one token
                input_ids = torch.cat((input_ids, token.to(input_ids.device)), dim=1)[:,1:]
                self_hidden_states = []
                input_emds = self.base_model.model.embed_tokens(input_ids)
                hidden_states = self.fc_first(torch.cat([input_emds, hidden_states],dim=-1))
                hidden_states_12 = self.approximation_embeding[0](
                    inputs_embeds=hidden_states,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids
                )[0]
                hidden_states = self.fc_second(torch.cat([input_emds, hidden_states_12],dim=-1))
                hidden_states_34 = self.approximation_embeding[1](
                    inputs_embeds=hidden_states,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids
                )[0]
               
                for i in range(self.amphista):
                    if i < self.amphista / 2:
                        self_hidden_states.append(self.amphista_head[i][0](hidden_states_12))
                    else:
                        self_hidden_states.append(self.amphista_head[i][0](hidden_states_34))
                self_hidden_states = torch.stack(self_hidden_states, dim=0) # (4, bs, seqlen, dim)
                self_hidden_states = torch.reshape(self_hidden_states.permute(1, 2, 0, 3), (-1, self.amphista, dim)) # (bs * seqlen, 4, dim)
                self_hidden_states = self.self_attention(self_hidden_states)
                self_hidden_states = torch.reshape(self_hidden_states, (bs, seqlen, self.amphista, dim)).permute(2, 0, 1, 3) # (4, bs, seqlen, dim)
                
                amphista_logits = []
                for i in range(self.amphista):
                    amphista_logits.append(self.amphista_head[i][-1](self_hidden_states[i,]))
                return torch.stack(amphista_logits, dim=0), orig

            else:  # just for verification in a single forward
                return hidden_states, orig

        




