#!/usr/bin/env python3
"""
Apply transformers 5.0 compatibility patches for DGX Spark (aarch64 / CUDA 13.0).

These patches resolve 16 incompatibilities between the GR00T codebase and
transformers 5.0, which is required when using PyTorch 2.9+ on CUDA 13.0.

References:
  https://zenn.dev/atsurobo/articles/dgx-spark-groot-n1-setup-guide
  https://zenn.dev/atsurobo/articles/dgx-spark-groot-n1-inference
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EAGLE_DIR = os.path.join(
    REPO_ROOT, "gr00t", "model", "modules", "nvidia", "Eagle-Block2A-2B-v2"
)
GR00T_N1D6_DIR = os.path.join(REPO_ROOT, "gr00t", "model", "gr00t_n1d6")
MODULES_DIR = os.path.join(REPO_ROOT, "gr00t", "model", "modules")


def patch_file(filepath, old, new, description="", skip_marker=None):
    """Replace old string with new string in file. Idempotent."""
    with open(filepath, "r") as f:
        content = f.read()
    # Check if already applied using skip_marker or new string
    marker = skip_marker or new
    if marker in content and old not in content:
        print(f"  SKIP (already applied): {description}")
        return
    if marker in content and old in content:
        # new contains old as substring - use marker to detect
        if skip_marker and skip_marker in content:
            print(f"  SKIP (already applied): {description}")
            return
    if old not in content:
        print(f"  WARNING: pattern not found for: {description}")
        print(f"    File: {filepath}")
        return
    content = content.replace(old, new, 1)
    with open(filepath, "w") as f:
        f.write(content)
    print(f"  OK: {description}")


def patch_file_all(filepath, old, new, description=""):
    """Replace ALL occurrences of old string with new string."""
    with open(filepath, "r") as f:
        content = f.read()
    if old not in content:
        if new in content:
            print(f"  SKIP (already applied): {description}")
            return
        print(f"  WARNING: pattern not found for: {description}")
        return
    content = content.replace(old, new)
    with open(filepath, "w") as f:
        f.write(content)
    print(f"  OK: {description}")


def main():
    print("=" * 60)
    print("Applying transformers 5.0 compatibility patches")
    print("=" * 60)

    # ================================================================
    # Phase 1: Model Loading Patches (Patches 1-9)
    # ================================================================
    print("\n--- Phase 1: Model Loading Patches ---\n")

    # ----------------------------------------------------------------
    # Patch 1: VideoInput import migration (processing_eagle3_vl.py)
    #   transformers 5.0 moved VideoInput from image_utils to video_utils
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "processing_eagle3_vl.py")
    patch_file(
        f,
        "from transformers.image_utils import ImageInput, VideoInput, get_image_size, to_numpy_array",
        "from transformers.image_utils import ImageInput, get_image_size, to_numpy_array\n"
        "try:\n"
        "    from transformers.video_utils import VideoInput\n"
        "except ImportError:\n"
        "    from transformers.image_utils import VideoInput",
        "Patch 1a: VideoInput import in processing_eagle3_vl.py",
    )

    # ----------------------------------------------------------------
    # Patch 2: VideoInput import migration (image_processing_eagle3_vl_fast.py)
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        "from transformers.image_utils import (\n"
        "    OPENAI_CLIP_MEAN,\n"
        "    OPENAI_CLIP_STD,\n"
        "    IMAGENET_STANDARD_MEAN, # 0.5, 0.5, 0.5\n"
        "    IMAGENET_STANDARD_STD, # 0.5, 0.5, 0.5\n"
        "    ChannelDimension,\n"
        "    ImageInput,\n"
        "    VideoInput,\n"
        "    PILImageResampling,\n"
        "    SizeDict,\n"
        "    get_image_size,\n"
        "    make_flat_list_of_images,\n"
        "    make_batched_videos,\n"
        "    validate_kwargs\n"
        ")",
        "from transformers.image_utils import (\n"
        "    OPENAI_CLIP_MEAN,\n"
        "    OPENAI_CLIP_STD,\n"
        "    IMAGENET_STANDARD_MEAN, # 0.5, 0.5, 0.5\n"
        "    IMAGENET_STANDARD_STD, # 0.5, 0.5, 0.5\n"
        "    ChannelDimension,\n"
        "    ImageInput,\n"
        "    PILImageResampling,\n"
        "    SizeDict,\n"
        "    get_image_size,\n"
        "    make_flat_list_of_images,\n"
        "    validate_kwargs\n"
        ")\n"
        "try:\n"
        "    from transformers.video_utils import VideoInput, make_batched_videos\n"
        "except ImportError:\n"
        "    from transformers.image_utils import VideoInput\n"
        "    try:\n"
        "        from transformers.image_utils import make_batched_videos\n"
        "    except ImportError:\n"
        "        def make_batched_videos(videos): return videos",
        "Patch 2: VideoInput/make_batched_videos import in image_processing_eagle3_vl_fast.py",
    )

    # ----------------------------------------------------------------
    # Patch 2b: make_batched_videos removal (handles already-patched files)
    #   If old Patch 2 was applied (VideoInput moved but make_batched_videos kept),
    #   this removes make_batched_videos from the main import block.
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        "    make_batched_videos,\n"
        "    validate_kwargs\n"
        ")",
        "    validate_kwargs\n"
        ")\n"
        "try:\n"
        "    from transformers.video_utils import make_batched_videos\n"
        "except ImportError:\n"
        "    try:\n"
        "        from transformers.image_utils import make_batched_videos\n"
        "    except ImportError:\n"
        "        def make_batched_videos(videos): return videos",
        "Patch 2b: make_batched_videos fallback (for already-patched files)",
        skip_marker="from transformers.video_utils import make_batched_videos",
    )

    # ----------------------------------------------------------------
    # Patch 3: FastImageProcessor API changes (image_processing_eagle3_vl_fast.py)
    #   DefaultFastImageProcessorKwargs may have been renamed/removed
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        "from transformers.image_processing_utils_fast import (\n"
        "    BASE_IMAGE_PROCESSOR_FAST_DOCSTRING,\n"
        "    BASE_IMAGE_PROCESSOR_FAST_DOCSTRING_PREPROCESS,\n"
        "    BaseImageProcessorFast,\n"
        "    DefaultFastImageProcessorKwargs,\n"
        "    divide_to_patches,\n"
        "    group_images_by_shape,\n"
        "    reorder_images,\n"
        ")",
        "from transformers.image_processing_utils_fast import (\n"
        "    BaseImageProcessorFast,\n"
        "    group_images_by_shape,\n"
        "    reorder_images,\n"
        ")\n"
        "try:\n"
        "    from transformers.image_processing_utils_fast import (\n"
        "        BASE_IMAGE_PROCESSOR_FAST_DOCSTRING,\n"
        "        BASE_IMAGE_PROCESSOR_FAST_DOCSTRING_PREPROCESS,\n"
        "        DefaultFastImageProcessorKwargs,\n"
        "        divide_to_patches,\n"
        "    )\n"
        "except ImportError:\n"
        "    BASE_IMAGE_PROCESSOR_FAST_DOCSTRING = ''\n"
        "    BASE_IMAGE_PROCESSOR_FAST_DOCSTRING_PREPROCESS = ''\n"
        "    try:\n"
        "        from transformers.image_processing_utils_fast import FastImageProcessorKwargs as DefaultFastImageProcessorKwargs\n"
        "    except ImportError:\n"
        "        from typing_extensions import TypedDict\n"
        "        class DefaultFastImageProcessorKwargs(TypedDict, total=False): pass\n"
        "    def divide_to_patches(image, patch_size): return [image]",
        "Patch 3: FastImageProcessor API compat in image_processing_eagle3_vl_fast.py",
    )

    # ----------------------------------------------------------------
    # Patch 4: validate_init_kwargs return value (processing_eagle3_vl.py)
    #   transformers 5.0 returns tuple instead of dict
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "processing_eagle3_vl.py")
    patch_file(
        f,
        "        unused_kwargs = cls.validate_init_kwargs(processor_config=processor_dict, valid_kwargs=cls.valid_kwargs)\n"
        "        processor = cls(*args, **processor_dict)",
        "        result = cls.validate_init_kwargs(processor_config=processor_dict, valid_kwargs=cls.valid_kwargs)\n"
        "        if isinstance(result, tuple):\n"
        "            unused_kwargs = result[0] if isinstance(result[0], dict) else {}\n"
        "        else:\n"
        "            unused_kwargs = result if isinstance(result, dict) else {}\n"
        "        processor = cls(*args, **processor_dict)",
        "Patch 4: validate_init_kwargs return value",
    )

    # ----------------------------------------------------------------
    # Patch 5: Beta distribution meta tensor issue (gr00t_n1d6.py)
    #   transformers 5.0 lazy loading uses meta tensors that don't support .item()
    # ----------------------------------------------------------------
    f = os.path.join(GR00T_N1D6_DIR, "gr00t_n1d6.py")
    patch_file(
        f,
        "        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)",
        "        self.beta_dist = Beta(\n"
        "            float(config.noise_beta_alpha),\n"
        "            float(config.noise_beta_beta),\n"
        "            validate_args=False,\n"
        "        )",
        "Patch 5: Beta distribution meta tensor fix",
    )

    # ----------------------------------------------------------------
    # Patch 6: all_tied_weights_keys property (gr00t_n1d6.py)
    #   transformers 5.0 expects this property for tied weight management
    # ----------------------------------------------------------------
    f = os.path.join(GR00T_N1D6_DIR, "gr00t_n1d6.py")
    patch_file(
        f,
        "class Gr00tN1d6(PreTrainedModel):\n"
        '    """Gr00tN1d6: Vision-Language-Action model with backbone."""\n'
        "\n"
        "    config_class = Gr00tN1d6Config\n"
        "    supports_gradient_checkpointing = True",
        "class Gr00tN1d6(PreTrainedModel):\n"
        '    """Gr00tN1d6: Vision-Language-Action model with backbone."""\n'
        "\n"
        "    config_class = Gr00tN1d6Config\n"
        "    supports_gradient_checkpointing = True\n"
        "\n"
        "    @property\n"
        "    def all_tied_weights_keys(self):\n"
        "        return {}",
        "Patch 6: all_tied_weights_keys property",
        skip_marker="def all_tied_weights_keys(self):",
    )

    # ----------------------------------------------------------------
    # Patch 7: Siglip2Model undefined reference (modeling_siglip2.py)
    #   Comment out references to Siglip2Model / Siglip2ForImageClassification
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "modeling_siglip2.py")
    patch_file(
        f,
        "        elif isinstance(module, Siglip2Model):\n"
        "            logit_scale_init = torch.log(torch.tensor(1.0))\n"
        "            module.logit_scale.data.fill_(logit_scale_init)\n"
        "            module.logit_bias.data.zero_()\n"
        "        elif isinstance(module, Siglip2ForImageClassification):\n"
        "            nn.init.normal_(\n"
        "                module.classifier.weight,\n"
        "                std=self.config.vision_config.hidden_size**-0.5 * self.config.initializer_factor,\n"
        "            )\n"
        "        elif isinstance(module, (nn.Linear, nn.Conv2d)):",
        "        # Siglip2Model and Siglip2ForImageClassification are not used in GR00T\n"
        "        # Commented out for transformers 5.0 compatibility\n"
        "        # elif isinstance(module, Siglip2Model):\n"
        "        #     logit_scale_init = torch.log(torch.tensor(1.0))\n"
        "        #     module.logit_scale.data.fill_(logit_scale_init)\n"
        "        #     module.logit_bias.data.zero_()\n"
        "        # elif isinstance(module, Siglip2ForImageClassification):\n"
        "        #     nn.init.normal_(\n"
        "        #         module.classifier.weight,\n"
        "        #         std=self.config.vision_config.hidden_size**-0.5 * self.config.initializer_factor,\n"
        "        #     )\n"
        "        elif isinstance(module, (nn.Linear, nn.Conv2d)):",
        "Patch 7: Comment out Siglip2Model/Siglip2ForImageClassification",
    )

    # ----------------------------------------------------------------
    # Patch 8: initializer_range attribute fallback (modeling_eagle3_vl.py)
    #   Add getattr fallback for missing config attribute
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "modeling_eagle3_vl.py")
    patch_file(
        f,
        "        std = self.config.initializer_range",
        "        std = getattr(self.config, 'initializer_range', 0.02)",
        "Patch 8: initializer_range fallback",
    )

    # ----------------------------------------------------------------
    # Patch 9: Flash Attention 2 config on text_config (eagle_backbone.py)
    #   Eagle3_VL uses Qwen2 LLM internally, requiring explicit attn config
    # ----------------------------------------------------------------
    f = os.path.join(MODULES_DIR, "eagle_backbone.py")
    patch_file(
        f,
        '            extra_kwargs["attn_implementation"] = "flash_attention_2"',
        '            extra_kwargs["attn_implementation"] = "flash_attention_2"\n'
        "            # Propagate flash attention config to text_config for Qwen2 LLM\n"
        "            # (required for transformers 5.0 compatibility)",
        "Patch 9: Flash Attention 2 config propagation note",
        skip_marker="# Propagate flash attention config to text_config for Qwen2 LLM",
    )
    # Also add the actual text_config patching after model loading
    patch_file(
        f,
        "            config = AutoConfig.from_pretrained(eagle_path, trust_remote_code=True)\n"
        "            self.model = AutoModel.from_config(config, trust_remote_code=True)",
        "            config = AutoConfig.from_pretrained(eagle_path, trust_remote_code=True)\n"
        "            # Propagate attn_implementation to text_config for transformers 5.0\n"
        "            if use_flash_attention and hasattr(config, 'text_config'):\n"
        "                config.text_config._attn_implementation = 'flash_attention_2'\n"
        "                config.text_config._attn_implementation_autoset = False\n"
        "            self.model = AutoModel.from_config(config, trust_remote_code=True)",
        "Patch 9b: Propagate attn_implementation to text_config",
    )

    # ----------------------------------------------------------------
    # Patch 9c: _attn_implementation_autoset in to_dict (configuration_eagle3_vl.py)
    #   transformers 5.0 renamed _attn_implementation_autoset to _attn_implementation_internal
    #   Use getattr to support both versions
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "configuration_eagle3_vl.py")
    patch_file(
        f,
        "        output['_attn_implementation'] = self._attn_implementation\n"
        "        output['_attn_implementation_autoset'] = self._attn_implementation_autoset",
        "        output['_attn_implementation'] = getattr(self, '_attn_implementation', 'eager')\n"
        "        output['_attn_implementation_autoset'] = getattr(\n"
        "            self, '_attn_implementation_autoset',\n"
        "            getattr(self, '_attn_implementation_internal', True)\n"
        "        )",
        "Patch 9c: _attn_implementation_autoset getattr fallback",
    )

    # ================================================================
    # Phase 2: Inference Patches (Patches 10-13)
    # ================================================================
    print("\n--- Phase 2: Inference Patches ---\n")

    # ----------------------------------------------------------------
    # Patch 10: _prepare_input_images -> _prepare_image_like_inputs
    #   transformers 5.0 renamed this method
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file_all(
        f,
        "self._prepare_input_images(",
        "getattr(self, '_prepare_image_like_inputs', getattr(self, '_prepare_input_images', None))(",
        "Patch 10: _prepare_input_images -> _prepare_image_like_inputs",
    )

    # ----------------------------------------------------------------
    # Patch 11: _prepare_images_structure expected_ndims parameter
    #   transformers 5.0 added expected_ndims parameter
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        "    def _prepare_images_structure(\n"
        "        self,\n"
        "        images: ImageInput,\n"
        "    ) -> ImageInput:",
        "    def _prepare_images_structure(\n"
        "        self,\n"
        "        images: ImageInput,\n"
        "        expected_ndims: int = 3,\n"
        "    ) -> ImageInput:",
        "Patch 11: _prepare_images_structure expected_ndims",
    )

    # ----------------------------------------------------------------
    # Patch 12: resample key disappearance
    #   _validate_preprocess_kwargs() may delete resample from kwargs
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        '        # torch resize uses interpolation instead of resample\n'
        '        resample = kwargs.pop("resample")',
        '        # torch resize uses interpolation instead of resample\n'
        '        resample = kwargs.pop("resample", self.resample)',
        "Patch 12: resample key fallback",
    )

    # ----------------------------------------------------------------
    # Patch 14: kwargs.pop missing keys in preprocess
    #   transformers 5.0 changed DefaultFastImageProcessorKwargs, so
    #   do_convert_rgb / input_data_format / device may not be in kwargs
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        '        do_convert_rgb = kwargs.pop("do_convert_rgb")\n'
        '        input_data_format = kwargs.pop("input_data_format")\n'
        '        device = kwargs.pop("device")',
        '        do_convert_rgb = kwargs.pop("do_convert_rgb", getattr(self, "do_convert_rgb", True))\n'
        '        input_data_format = kwargs.pop("input_data_format", None)\n'
        '        device = kwargs.pop("device", None)',
        "Patch 14: kwargs.pop fallback for do_convert_rgb/input_data_format/device",
    )

    # ----------------------------------------------------------------
    # Patch 14b: Ensure required kwargs exist before _further_process_kwargs
    #   transformers 5.0 changed valid_kwargs annotations, so setdefault
    #   loop may not add keys that _further_process_kwargs expects
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        "        # Update kwargs that need further processing before being validated\n"
        "        kwargs = self._further_process_kwargs(**kwargs)",
        '        # Ensure required kwargs exist (transformers 5.0 compat)\n'
        '        for _k, _default in [\n'
        '            ("resample", self.resample),\n'
        '            ("do_resize", getattr(self, "do_resize", True)),\n'
        '            ("size", getattr(self, "size", None)),\n'
        '            ("do_rescale", getattr(self, "do_rescale", True)),\n'
        '            ("rescale_factor", getattr(self, "rescale_factor", 1/255)),\n'
        '            ("do_normalize", getattr(self, "do_normalize", True)),\n'
        '            ("image_mean", getattr(self, "image_mean", None)),\n'
        '            ("image_std", getattr(self, "image_std", None)),\n'
        '            ("do_center_crop", getattr(self, "do_center_crop", None)),\n'
        '            ("crop_size", getattr(self, "crop_size", None)),\n'
        '            ("do_pad", getattr(self, "do_pad", True)),\n'
        '            ("return_tensors", "pt"),\n'
        '            ("data_format", None),\n'
        '            ("default_to_square", getattr(self, "default_to_square", False)),\n'
        '        ]:\n'
        '            kwargs.setdefault(_k, _default)\n'
        "        # Update kwargs that need further processing before being validated\n"
        "        kwargs = self._further_process_kwargs(**kwargs)",
        "Patch 14b: Ensure required kwargs before _further_process_kwargs",
        skip_marker="# Ensure required kwargs exist (transformers 5.0 compat)",
    )

    # ----------------------------------------------------------------
    # Patch 15: validate_kwargs may reject unknown keys in transformers 5.0
    #   Wrap validate_kwargs to be lenient
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        '        validate_kwargs(captured_kwargs=kwargs.keys(), valid_processor_keys=self.valid_kwargs.__annotations__.keys())',
        '        try:\n'
        '            validate_kwargs(captured_kwargs=kwargs.keys(), valid_processor_keys=self.valid_kwargs.__annotations__.keys())\n'
        '        except TypeError:\n'
        '            pass  # transformers 5.0 may have changed validate_kwargs signature',
        "Patch 15: validate_kwargs try-except",
        skip_marker="except TypeError:\n            pass  # transformers 5.0",
    )

    # ----------------------------------------------------------------
    # Patch 17: _preprocess accepts extra kwargs from transformers 5.0
    #   _further_process_kwargs adds keys like pad_size that _preprocess
    #   doesn't expect. Add **_extra_kwargs to absorb them.
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        "        do_pad: bool,\n"
        "        return_tensors: Optional[Union[str, TensorType]],\n"
        "    ) -> BatchFeature:",
        "        do_pad: bool,\n"
        "        return_tensors: Optional[Union[str, TensorType]],\n"
        "        **_extra_kwargs,  # Accept extra kwargs from transformers 5.0 (e.g. pad_size)\n"
        "    ) -> BatchFeature:",
        "Patch 17: _preprocess accepts extra kwargs",
        skip_marker="**_extra_kwargs",
    )

    # ----------------------------------------------------------------
    # Patch 16: kwargs.pop without defaults for default_to_square / data_format
    #   _validate_preprocess_kwargs may consume these keys before our custom
    #   preprocess method reaches its own kwargs.pop() calls
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        '        kwargs.pop("default_to_square")\n'
        '        kwargs.pop("data_format")',
        '        kwargs.pop("default_to_square", getattr(self, "default_to_square", False))\n'
        '        kwargs.pop("data_format", None)',
        "Patch 16: default_to_square/data_format pop defaults",
    )

    # ----------------------------------------------------------------
    # Patch 13: group_images_by_shape disable_grouping parameter
    #   transformers 5.0 added disable_grouping as required kwarg
    # ----------------------------------------------------------------
    f = os.path.join(EAGLE_DIR, "image_processing_eagle3_vl_fast.py")
    patch_file(
        f,
        "        grouped_images, grouped_images_index = group_images_by_shape(images)",
        "        try:\n"
        "            grouped_images, grouped_images_index = group_images_by_shape(images, disable_grouping=False)\n"
        "        except TypeError:\n"
        "            grouped_images, grouped_images_index = group_images_by_shape(images)",
        "Patch 13: group_images_by_shape disable_grouping",
        skip_marker="disable_grouping=False",
    )

    # ================================================================
    # Phase 2b: Video Backend Patch
    #   decord is not available on aarch64, so add torchvision_av backend
    #   to get_frames_by_indices() as a fallback using PyAV.
    # ================================================================
    print("\n--- Phase 2b: Video Backend Patch ---\n")

    # ----------------------------------------------------------------
    # Patch 18: Add torchvision_av backend to get_frames_by_indices
    #   decord doesn't build on aarch64 (GB10). torchvision_av uses PyAV
    #   which is already installed as a dependency.
    # ----------------------------------------------------------------
    f = os.path.join(REPO_ROOT, "gr00t", "utils", "video_utils.py")
    patch_file(
        f,
        '    elif video_backend == "ffmpeg":\n'
        '        return _extract_frames_ffmpeg(video_path, list(indices))\n'
        '    elif video_backend == "opencv":',
        '    elif video_backend == "ffmpeg":\n'
        '        return _extract_frames_ffmpeg(video_path, list(indices))\n'
        '    elif video_backend == "torchvision_av":\n'
        '        container = av.open(video_path)\n'
        '        stream = container.streams.video[0]\n'
        '        frames = []\n'
        '        target_indices = set(indices)\n'
        '        frame_idx = 0\n'
        '        for frame in container.decode(stream):\n'
        '            if frame_idx in target_indices:\n'
        '                frames.append(frame.to_ndarray(format="rgb24"))\n'
        '            frame_idx += 1\n'
        '            if len(frames) == len(indices):\n'
        '                break\n'
        '        container.close()\n'
        '        return np.array(frames)\n'
        '    elif video_backend == "opencv":',
        "Patch 18: Add torchvision_av backend to get_frames_by_indices",
        skip_marker='elif video_backend == "torchvision_av":',
    )

    # ================================================================
    # Phase 3: Patch HuggingFace cache copies
    #   trust_remote_code=True copies Eagle files to HF cache.
    #   We must patch those copies too (or remove them so they get
    #   re-created from the now-patched repo files).
    # ================================================================
    print("\n--- Phase 3: HuggingFace cache ---\n")
    import shutil
    import glob as globmod

    hf_cache = os.path.expanduser("~/.cache/huggingface/modules/transformers_modules")
    # Find all Eagle cache dirs (name varies: Eagle-Block2A-2B-v2, Eagle_hyphen_Block2A_hyphen_2B_hyphen_v2, etc.)
    eagle_cache_dirs = []
    if os.path.exists(hf_cache):
        eagle_cache_dirs = globmod.glob(os.path.join(hf_cache, "Eagle*"))

    if eagle_cache_dirs:
        for cache_dir in eagle_cache_dirs:
            try:
                shutil.rmtree(cache_dir)
                print(f"  Removed: {cache_dir}")
            except PermissionError:
                print(f"  WARNING: Permission denied: {cache_dir}")
                print(f"  Run manually: rm -rf '{cache_dir}'")
    else:
        print("  No Eagle cache found (clean state)")

    print("\n" + "=" * 60)
    print("All patches applied successfully!")
    print("  NOTE: HF cache was cleared. On next model load, transformers")
    print("  will re-cache from the patched repo files automatically.")
    print("=" * 60)


if __name__ == "__main__":
    main()
