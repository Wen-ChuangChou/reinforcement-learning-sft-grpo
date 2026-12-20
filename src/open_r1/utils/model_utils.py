import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

try:
    from trl import ModelConfig, get_kbit_device_map, get_quantization_config
except ImportError:
    from trl import ModelConfig, get_quantization_config

    get_kbit_device_map = None

from ..configs import GRPOConfig, SFTConfig


def get_tokenizer(model_args: ModelConfig, training_args: SFTConfig | GRPOConfig) -> PreTrainedTokenizer:
    """Get the tokenizer for the model."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=getattr(
            model_args, "trust_remote_code", getattr(training_args, "trust_remote_code", False)
        ),
    )

    if training_args.chat_template is not None:
        tokenizer.chat_template = training_args.chat_template

    return tokenizer


def get_model(model_args: ModelConfig, training_args: SFTConfig | GRPOConfig) -> AutoModelForCausalLM:
    """Get the model"""
    raw_dtype = getattr(model_args, "torch_dtype", None)
    if raw_dtype is None:
        raw_dtype = getattr(model_args, "dtype", None)
    torch_dtype = raw_dtype if raw_dtype in ["auto", None] else getattr(torch, raw_dtype)
    quantization_config = get_quantization_config(model_args)
    use_grad_ckpt = bool(
        training_args.gradient_checkpointing or getattr(training_args, "activation_checkpointing", False)
    )
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=getattr(
            model_args, "trust_remote_code", getattr(training_args, "trust_remote_code", False)
        ),
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if use_grad_ckpt else True,
        device_map=(get_kbit_device_map() if get_kbit_device_map is not None else "auto")
        if quantization_config is not None
        else None,
        quantization_config=quantization_config,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        **model_kwargs,
    )
    return model
