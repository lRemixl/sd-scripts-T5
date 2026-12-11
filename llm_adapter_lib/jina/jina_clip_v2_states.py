"""
Module providing a wrapper class for Jina-clip-v2 model to extract hidden states.

This module defines a simple interface for using Jina-clip-v2's text encoder model
to generate hidden states from text inputs, which can then be cached and used by
components like the JinaToSDXLAdapter.
"""

import os
import torch
from pathlib import Path
from typing import List, Dict, Optional, Sequence, Tuple
from library.jina_tokenization import prepare_jina_text_inputs
from library.transformers_compat import (
    JINA_CLIP_TRUST_REMOTE_CODE,
    ensure_legacy_clip_symbols,
    jina_clip_load_context,
    load_jina_clip_tokenizer,
    pretrained_dtype_kwargs,
    repair_jina_clip_nonpersistent_buffers,
)

ensure_legacy_clip_symbols()

from transformers import AutoImageProcessor, AutoModel
import torch.nn.functional as F


def restore_text_sequence_shape(
    state: torch.Tensor,
    attention_mask: torch.Tensor,
    label: str = "Jina hidden state",
) -> torch.Tensor:
    """Restore flash-attention's unpadded ``[valid_tokens, D]`` layer output."""
    if not isinstance(state, torch.Tensor):
        raise TypeError(f"{label} must be a Tensor, got {type(state)}.")
    while state.dim() > 3 and state.shape[0] == 1:
        state = state.squeeze(0)

    batch, sequence = attention_mask.shape
    if state.dim() == 3:
        if tuple(state.shape[:2]) != (batch, sequence):
            raise RuntimeError(
                f"{label} has sequence shape {tuple(state.shape[:2])}, expected {(batch, sequence)}."
            )
        return state
    if state.dim() != 2:
        raise RuntimeError(
            f"{label} must be [B, L, D] or flattened [tokens, D], got {tuple(state.shape)}."
        )

    if state.shape[0] == batch * sequence:
        return state.reshape(batch, sequence, state.shape[-1])

    valid_mask = attention_mask.to(device=state.device, dtype=torch.bool)
    valid_tokens = int(valid_mask.sum().item())
    if state.shape[0] != valid_tokens:
        raise RuntimeError(
            f"{label} contains {state.shape[0]} flattened tokens, but the attention mask has "
            f"{valid_tokens} valid tokens ({batch}x{sequence} padded shape)."
        )
    restored = state.new_zeros(batch, sequence, state.shape[-1])
    restored[valid_mask] = state
    return restored


def assemble_selected_text_states(
    captured_states: List[torch.Tensor],
    final_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_numbers: Tuple[int, ...],
    final_layer_number: int,
) -> torch.Tensor:
    """Restore and stack selected layer hooks as ``[B, layers, L, D]``."""
    if len(captured_states) != len(layer_numbers):
        raise RuntimeError(
            f"Captured {len(captured_states)} states for {len(layer_numbers)} requested layers."
        )
    # Substitute the normalized final state before stacking. Stacking all raw
    # hooks and then concatenating the replacement duplicates the entire batch.
    selected = torch.stack(
        [
            restore_text_sequence_shape(
                final_hidden_state if index == len(layer_numbers) - 1 and layer_number == final_layer_number else state,
                attention_mask,
                f"Jina text layer h{layer_number}",
            )
            for index, (layer_number, state) in enumerate(zip(layer_numbers, captured_states))
        ],
        dim=1,
    )
    return selected




class JinaStates:
    """
    Extracts hidden states from jina-clip-v2 dynamically using PyTorch hooks.
    This safely bypasses Jina's custom wrappers without needing hardcoded model paths.
    """

    def __init__(self,
                 model_id: str,
                 device: str = "cpu",
                 dtype: torch.dtype = torch.bfloat16,
                 max_length: int = 512,
                 custom_train_jina: bool = False,
                 init_add_artist_tag=False,
                 keep_vision_model: bool = False,
                 image_only: bool = False,
                 num_hidden_state_layers: int = 1,
                 hidden_state_layer_indices: Optional[Tuple[int, ...]] = None,
                 revision: Optional[str] = None,
                 code_revision: Optional[str] = None,
                 local_files_only: bool = False):
        
        if custom_train_jina or keep_vision_model or image_only or init_add_artist_tag:
            raise ValueError("This release supports only the frozen Jina text tower")
        self.max_length = max_length
        self.device = device
        self.dtype = dtype
        self.custom_train_jina = custom_train_jina
        self.keep_vision_model = keep_vision_model
        self.image_only = image_only
        self.revision = revision
        self.code_revision = code_revision
        # A local model selection must stay local. Jina's trusted architecture
        # performs a nested AutoModel.from_config lookup for jina-embeddings-v3,
        # which otherwise may contact the Hub even though model_id is a directory.
        self.local_files_only = bool(local_files_only or Path(model_id).is_dir())
        self.num_hidden_state_layers = int(num_hidden_state_layers)
        if self.num_hidden_state_layers not in (1, 4):
            raise ValueError("num_hidden_state_layers must be either 1 (V2) or 4 (V3).")
        self.hidden_state_layer_indices = (
            tuple(int(index) for index in hidden_state_layer_indices)
            if hidden_state_layer_indices is not None
            else None
        )
        if self.hidden_state_layer_indices is not None:
            if not self.hidden_state_layer_indices:
                raise ValueError("hidden_state_layer_indices cannot be empty.")
            if len(set(self.hidden_state_layer_indices)) != len(self.hidden_state_layer_indices):
                raise ValueError("hidden_state_layer_indices cannot contain duplicates.")
            if tuple(sorted(self.hidden_state_layer_indices)) != self.hidden_state_layer_indices:
                raise ValueError("hidden_state_layer_indices must be in increasing encoder-depth order.")
        self.image_processor = None
        self.tokenizer = None
        if not image_only:
            print(f"Loading tokenizer from {model_id}...")
            self.tokenizer = load_jina_clip_tokenizer(
                model_id,
                local_files_only=self.local_files_only,
                revision=self.revision,
            )
        if keep_vision_model or image_only:
            self.image_processor = AutoImageProcessor.from_pretrained(
                model_id,
                trust_remote_code=JINA_CLIP_TRUST_REMOTE_CODE,
                local_files_only=self.local_files_only,
                revision=self.revision,
                use_fast=True
            )
        
        print(f"Loading model from {model_id}...")
        model_load_kwargs = {
            "low_cpu_mem_usage": False,
            "trust_remote_code": JINA_CLIP_TRUST_REMOTE_CODE,
            "local_files_only": self.local_files_only,
            **pretrained_dtype_kwargs(dtype),
        }
        if self.revision is not None:
            model_load_kwargs["revision"] = self.revision
        if self.code_revision is not None:
            model_load_kwargs["code_revision"] = self.code_revision
        with jina_clip_load_context(local_files_only=self.local_files_only):
            self.model = AutoModel.from_pretrained(model_id, **model_load_kwargs)
        print(
            "Loaded Jina custom architecture with trust_remote_code=True: "
            f"{self.model.__class__.__module__}.{self.model.__class__.__name__}"
        )
        buffer_repair = repair_jina_clip_nonpersistent_buffers(self.model)
        if buffer_repair["repaired"]:
            print(
                "Reinitialized Jina checkpoint-omitted buffers left uninitialized by the Transformers loader: "
                f"{buffer_repair['lora_dropout_masks']} LoRA masks, "
                f"{buffer_repair['rotary_inv_freq']} text rotary frequency buffers, "
                f"{buffer_repair['eva_rotary_freqs']} EVA vision rotary frequency buffers."
            )
        self.model.to(device)
        
        # 1. Unload the Vision Tower to save massive VRAM
        if hasattr(self.model, "vision_model") and not keep_vision_model:
            del self.model.vision_model
            torch.cuda.empty_cache()
            print("Vision tower successfully unloaded to save VRAM.")

        if image_only:
            self._unload_text_tower()
            self.model.requires_grad_(False)
            self.model.eval()
            self.hidden_states_cache = None
            self.hidden_state_layers_cache = None
            self.encoder_module = None
            self.layer_list = None
            print("Jina image-only mode: text tower unloaded, vision tower kept for IP-Adapter.")
            return
            
        self.model.eval()
        
        # 2. Dynamically locate the main text transformer and attach a forward hook
        # This allows us to intercept the sequence hidden_states regardless of how Jina wraps it.
        self.hidden_states_cache = None
        self.hidden_state_layers_cache = None
        self.encoder_module = None
        self.layer_list = None
        
        for name, module in self.model.named_modules():
            # Exclude anything vision-related just in case
            if 'vision' in name.lower():
                continue
                
            # Transformers house their sequence layers in ModuleLists
            has_layer = hasattr(module, 'layer') and isinstance(getattr(module, 'layer'), torch.nn.ModuleList)
            has_layers = hasattr(module, 'layers') and isinstance(getattr(module, 'layers'), torch.nn.ModuleList)
            has_block = hasattr(module, 'block') and isinstance(getattr(module, 'block'), torch.nn.ModuleList)
            has_blocks = hasattr(module, 'blocks') and isinstance(getattr(module, 'blocks'), torch.nn.ModuleList)
            
            if has_layer or has_layers or has_block or has_blocks:
                layer_list = (getattr(module, 'layer', None) or getattr(module, 'layers', None) or 
                              getattr(module, 'block', None) or getattr(module, 'blocks', None))
                # Ensure it's the main transformer backbone (has multiple layers)
                if layer_list is not None and len(layer_list) > 1:
                    self.encoder_module = module
                    self.layer_list = layer_list
                    break
                    
        if self.encoder_module is None:
            raise RuntimeError("Could not identify the text encoder module to attach a hook. Check model structure.")
        if self.num_hidden_state_layers > len(self.layer_list):
            raise ValueError(
                f"Requested the final {self.num_hidden_state_layers} Jina text layers, "
                f"but the encoder only has {len(self.layer_list)} layers."
            )
        if self.hidden_state_layer_indices is not None:
            invalid_indices = [
                index
                for index in self.hidden_state_layer_indices
                if index < 1 or index > len(self.layer_list)
            ]
            if invalid_indices:
                raise ValueError(
                    "Requested Jina text layer indices are outside the encoder's one-based range "
                    f"1-{len(self.layer_list)}: {invalid_indices}."
                )
        # Capture only the requested layers. Asking the transformer for
        # output_hidden_states materializes all 24 padded layers, which is
        # unnecessarily expensive for large training batches. Flash attention
        # exposes unpadded 2-D layer tensors to these hooks; they are restored
        # with the attention mask in __call__.
        # Added
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        
        if self.custom_train_jina:
            for name, module in self.model.named_modules():
                if 'vision' in name.lower():
                    continue
                if isinstance(module, torch.nn.Embedding):
                    for param in module.parameters():
                        param.requires_grad = True
                    module.train() 

            num_layers = len(self.layer_list)
            for i in range(num_layers - 2, num_layers):
                for param in self.layer_list[i].parameters():
                    param.requires_grad = True
                self.layer_list[i].train() 
                
            if hasattr(self.model, 'text_projection'):
                for param in getattr(self.model, 'text_projection').parameters():
                    param.requires_grad = True

            print(f"Jina Training ENABLED: Unfrozen text embeddings and the last 2 layers.")
        else:
            print("Jina Training DISABLED: Model is completely frozen.")
        if init_add_artist_tag:
            print("!!!Init add artist tag!!!")
            special_tokens_dict = {'additional_special_tokens': ['<artist>']}
            num_added_toks = self.tokenizer.add_special_tokens(special_tokens_dict)
            new_token_id = self.tokenizer.convert_tokens_to_ids("<artist>")
            print(f"Added token <artist> with ID: {new_token_id}")
            # Resize text encoder's embeddings
            self.model.resize_token_embeddings(len(self.tokenizer)) # could be self.model.text_model instead
            
            # Get the ID of a sensible initializer word (e.g., "artist")
            embeddings = self.model.get_input_embeddings() # could be self.model.text_model instead
            init_token_ids = self.tokenizer.encode("artist", add_special_tokens=False)
            init_token_id = init_token_ids[0]
            # Copy the pre-trained weights from "artist" to "<artist>"
            with torch.no_grad():
                embeddings.weight[new_token_id] = embeddings.weight[init_token_id].clone()


        # End of added
        def sequence_tensor(output):
            # Output from encoder is typically BaseModelOutput or a tuple
            if hasattr(output, 'last_hidden_state'):
                output = output.last_hidden_state
            elif isinstance(output, (tuple, list)):
                output = output[0]
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(
                    f"Jina text layer hook expected a Tensor output, got {type(output)}."
                )
            return output

        def forward_hook(module, args, output):
            self.hidden_states_cache = sequence_tensor(output)
                
        self.encoder_module.register_forward_hook(forward_hook)
        print(f"Successfully attached hidden-state hook to: {self.encoder_module.__class__.__name__}")

        captured_layer_indices = None
        if self.hidden_state_layer_indices is not None:
            captured_layer_indices = self.hidden_state_layer_indices
        elif self.num_hidden_state_layers > 1:
            first_layer_index = len(self.layer_list) - self.num_hidden_state_layers
            captured_layer_indices = tuple(
                range(first_layer_index + 1, len(self.layer_list) + 1)
            )

        if captured_layer_indices is not None:
            self.hidden_state_layers_cache = [None] * len(captured_layer_indices)
            for cache_index, one_based_index in enumerate(captured_layer_indices):
                layer = self.layer_list[one_based_index - 1]
                def layer_hook(module, args, output, cache_index=cache_index):
                    self.hidden_state_layers_cache[cache_index] = sequence_tensor(output)

                layer.register_forward_hook(layer_hook)

            print(
                "Successfully attached hidden-state hooks to Jina text layers "
                f"{', '.join(str(index) for index in captured_layer_indices)}."
            )






    def mean_pooling(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Fallback mean pooling mirroring Jina-embeddings-v3."""
        hidden_states_f32 = hidden_states.to(torch.float32)
        # Broadcast a [B, L, 1] mask instead of materializing [B, L, D] FP32
        # mask storage. The denominator is the same for every hidden channel.
        input_mask_expanded = attention_mask.unsqueeze(-1).to(device=hidden_states.device, dtype=torch.float32)
        
        sum_embeddings = torch.sum(hidden_states_f32 * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        
        pooled = sum_embeddings / sum_mask
        return pooled.to(self.dtype)

    def prepare_text_inputs(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Tokenize captions with the same contract used by DataLoader workers."""
        return prepare_jina_text_inputs(self.tokenizer, texts, self.max_length)

    def inspect_text_inputs(self, texts: List[str]) -> List[Dict[str, object]]:
        """Describe truncation and padding for captions without running the Jina model."""
        texts = [str(text) for text in texts]
        raw_inputs = self.tokenizer(texts, padding=False, truncation=False)
        prepared_inputs = self.prepare_text_inputs(texts)
        attention_mask = prepared_inputs["attention_mask"]
        padded_token_count = int(prepared_inputs["input_ids"].shape[1])

        summaries = []
        for index, text in enumerate(texts):
            raw_token_count = len(raw_inputs["input_ids"][index])
            retained_token_count = int(attention_mask[index].sum().item())
            summaries.append(
                {
                    "text": text,
                    "character_count": len(text),
                    "raw_token_count": raw_token_count,
                    "retained_token_count": retained_token_count,
                    "padded_token_count": padded_token_count,
                    "max_length": self.max_length,
                    "truncated": raw_token_count > self.max_length,
                }
            )
        return summaries

    def __call__(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        return self.encode_tokenized(self.prepare_text_inputs(texts))

    def encode_tokenized(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Encode padded token tensors, including CPU-tokenized TPU batches.

        This shares the ordinary caption path's layer hooks and official pooled
        feature while keeping tokenization out of the accelerator graph.
        """
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.set_grad_enabled(self.custom_train_jina):
            self.hidden_states_cache = None
            if self.hidden_state_layer_indices is not None:
                self.hidden_state_layers_cache = [None] * len(self.hidden_state_layer_indices)
            elif self.num_hidden_state_layers > 1:
                self.hidden_state_layers_cache = [None] * self.num_hidden_state_layers
            
            hidden_state_layers = None
            # Forward pass: Standard extraction that triggers our hooks.
            if hasattr(self.model, 'get_text_features'):
                pooled_state = self.model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )
            else:
                out = self.model.text_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )
                if hasattr(out, 'text_embeds'):
                    pooled_state = out.text_embeds
                elif hasattr(out, 'pooler_output'):
                    pooled_state = out.pooler_output
                elif isinstance(out, tuple):
                    pooled_state = out[1] if len(out) > 1 else out[0]
                else:
                    pooled_state = out
            
            # Ensure the hook successfully captured the sequence states
            if self.hidden_states_cache is None:
                raise RuntimeError("Forward hook did not capture hidden states. The encoder module was bypassed.")

            hidden_states = restore_text_sequence_shape(
                self.hidden_states_cache,
                inputs["attention_mask"],
                "Jina final text state",
            )
            hidden_states = hidden_states.to(self.dtype)
            final_mean_pooled_state = self.mean_pooling(
                hidden_states,
                inputs["attention_mask"],
            )
            # Preserve Jina's official get_text_features result. Redesigned V3
            # intentionally uses this pre-retrieval-normalization representation.
            if not isinstance(pooled_state, torch.Tensor):
                pooled_state = final_mean_pooled_state
            pooled_state = pooled_state.to(self.dtype)

            if (
                hidden_state_layers is None
                and (self.hidden_state_layer_indices is not None or self.num_hidden_state_layers > 1)
            ):
                missing_layers = [
                    index
                    for index, state in enumerate(self.hidden_state_layers_cache)
                    if state is None
                ]
                if missing_layers:
                    raise RuntimeError(
                        "Forward hooks did not capture all requested Jina text layers. "
                        f"Missing cache indices: {missing_layers}."
                    )
                layer_numbers = (
                    self.hidden_state_layer_indices
                    if self.hidden_state_layer_indices is not None
                    else tuple(
                        range(
                            len(self.layer_list) - self.num_hidden_state_layers + 1,
                            len(self.layer_list) + 1,
                        )
                    )
                )
                hidden_state_layers = assemble_selected_text_states(
                    self.hidden_state_layers_cache,
                    hidden_states,
                    inputs["attention_mask"],
                    layer_numbers,
                    len(self.layer_list),
                )
            if hidden_state_layers is not None:
                hidden_state_layers = hidden_state_layers.to(self.dtype)
            
        outputs = {
            "jina_hidden_states": hidden_states,
            "jina_mean_pooled_state": pooled_state,
            "jina_final_mean_pooled_state": final_mean_pooled_state,
            "attention_mask": inputs["attention_mask"]
        }
        if self.hidden_state_layer_indices is not None and hidden_state_layers is not None:
            outputs["jina_hidden_states_selected_layers"] = hidden_state_layers
        elif hidden_state_layers is not None:
            outputs["jina_hidden_states_last4"] = hidden_state_layers
        # Hooks are scratch storage, not a cross-batch cache. The returned
        # tensors keep their graphs; release the raw captured layer references
        # while the U-Net is training. Keep empty slots for any checkpoint
        # recomputation hooks that run later during a trainable Jina backward.
        self.hidden_states_cache = None
        if self.hidden_state_layers_cache is not None:
            self.hidden_state_layers_cache = [None] * len(self.hidden_state_layers_cache)
        return outputs






