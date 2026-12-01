import json
import os
import shutil
from importlib.util import find_spec
from pathlib import Path


MODELS = {
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit": "Qwen3-TTS 1.7B · 8-bit",
    "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit": "Qwen3-TTS 0.6B · 4-bit",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16": "Qwen3-TTS 1.7B · BF16",
    "k2-fsa/OmniVoice": "OmniVoice",
    "local/VoxCPM2-8bit": "VoxCPM2 · MLX 8-bit",
    "openbmb/VoxCPM2": "VoxCPM2 · PyTorch",
}
CHOICE_FILE = "tts-model.json"
VOX_MLX = "local/VoxCPM2-8bit"
CLI_MODELS = {
    "k2-fsa/OmniVoice": ("omnivoice-infer", "VoiceStudio/runtime/project"),
    "openbmb/VoxCPM2": ("voxcpm", "OmniVoice/engines/voxcpm2/voxcpm2"),
}


def engine_cli(model):
    command, app_dir = CLI_MODELS[model]
    bundled = Path.home() / "Library/Application Support" / app_dir / ".venv/bin" / command
    return str(bundled) if bundled.is_file() and os.access(bundled, os.X_OK) else shutil.which(command)


def vox_mlx_dir():
    default = Path.home() / ".local/share/kelongyin/models/VoxCPM2-8bit"
    return Path(os.environ.get("KELONGYIN_VOXCPM2_MLX_DIR", default)).expanduser()


def installed_models():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return {}
    extra_files = {
        "k2-fsa/OmniVoice": ("audio_tokenizer/model.safetensors", "audio_tokenizer/config.json", "tokenizer.json"),
        "openbmb/VoxCPM2": ("audiovae.pth", "tokenizer.json"),
    }
    available = {}
    for model, label in MODELS.items():
        if model == VOX_MLX:
            weights = vox_mlx_dir()
            files = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
            mlx_audio = find_spec("mlx_audio")
            has_engine = mlx_audio and any((Path(root) / "tts/models/voxcpm2").is_dir()
                                           for root in mlx_audio.submodule_search_locations or ())
            if has_engine and all((weights / f).is_file() for f in files):
                available[model] = label
            continue
        if model in CLI_MODELS and not engine_cli(model):
            continue
        files = ("config.json", "model.safetensors", *extra_files.get(model, ("speech_tokenizer/model.safetensors",)))
        if all(isinstance(try_to_load_from_cache(model, f), str) for f in files):
            available[model] = label
    return available


def _read_model(path, key):
    try:
        choice = json.loads(path.read_text("utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    model = choice.get(key) if isinstance(choice, dict) else None
    return model if isinstance(model, str) and model in MODELS else None


def recorded_model(directory):
    return _read_model(directory / CHOICE_FILE, "model")


def model_for_reference(reference):
    reference = Path(reference).expanduser().resolve()
    return recorded_model(reference.parent) or _read_model(reference.with_suffix(".json"), "tts_model")
