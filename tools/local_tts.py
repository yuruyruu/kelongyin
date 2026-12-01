"""Adapters for installed voice-cloning engines used with recorded references."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from recorder.model_choice import engine_cli, vox_mlx_dir


def render_cli(model, text, ref, transcript, lang, output):
    executable = engine_cli(model)
    if not executable:
        raise RuntimeError(f"本机找不到 {model} 的配音程序。")
    if model == "k2-fsa/OmniVoice":
        args = ["--model", model, "--text=" + text, "--ref_audio", str(ref),
                "--ref_text=" + transcript, "--language", lang, "--output", str(output)]
    else:
        args = ["clone", "--hf-model-id", model, "--text=" + text,
                "--prompt-audio", str(ref), "--prompt-text=" + transcript, "--output", str(output),
                "--local-files-only", "--no-optimize", "--no-denoiser"]
        if sys.platform == "darwin":
            args.extend(["--device", "cpu"])
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.setdefault("OMP_NUM_THREADS", "4")
    subprocess.run([executable, *args], env=env, check=True)
    return output


def load_vox_mlx():
    from mlx_audio.tts.utils import load_model

    # The MLX engine splits Chinese tokens itself. Load the local tokenizer data
    # with the built-in fast tokenizer and keep the original checkpoint untouched.
    source = vox_mlx_dir().resolve()
    with tempfile.TemporaryDirectory(prefix="kelongyin-vox-") as temporary:
        view = Path(temporary)
        for file in source.iterdir():
            if file.suffix in {".json", ".safetensors"} and file.name != "tokenizer_config.json":
                (view / file.name).symlink_to(file)
        config = json.loads((source / "tokenizer_config.json").read_text("utf-8"))
        config.pop("auto_map", None)
        config["tokenizer_class"] = "PreTrainedTokenizerFast"
        (view / "tokenizer_config.json").write_text(json.dumps(config), "utf-8")
        return load_model(view)
