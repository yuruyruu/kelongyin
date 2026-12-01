import json


MODELS = {
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit": "Qwen3-TTS 1.7B · 8-bit",
    "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit": "Qwen3-TTS 0.6B · 4-bit",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16": "Qwen3-TTS 1.7B · BF16",
}
CHOICE_FILE = "tts-model.json"


def installed_models():
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return {}
    files = ("config.json", "model.safetensors", "speech_tokenizer/model.safetensors")
    return {
        model: label for model, label in MODELS.items()
        if all(isinstance(try_to_load_from_cache(model, file), str) for file in files)
    }


def recorded_model(directory):
    try:
        choice = json.loads((directory / CHOICE_FILE).read_text("utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    model = choice.get("model") if isinstance(choice, dict) else None
    return model if isinstance(model, str) and model in MODELS else None
