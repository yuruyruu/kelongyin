"""Recording directories and their saved state."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from model_choice import CHOICE_FILE


def absolute_folder(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请输入保存路径")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("请输入完整路径，例如 ~/Desktop/参考录音")
    return path.resolve()


def browse_folder(value):
    path = absolute_folder(value)
    with os.scandir(path) as entries:
        children = sorted((e.name for e in entries if not e.name.startswith(".") and e.is_dir()), key=str.casefold)
    return {"path": str(path), "parent": str(path.parent), "children": children}


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=1)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def read_json(path, default):
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return default


class RecordingFolder:
    @staticmethod
    def key_for(path):
        return hashlib.sha256(os.fsencode(path)).hexdigest()

    def __init__(self, path):
        self.path = path
        self.key = self.key_for(path)
        self.takes = read_json(path / "takes.json", {})
        skipped = read_json(path / "skipped.json", [])
        if (not isinstance(self.takes, dict) or not isinstance(skipped, list)
                or any(not isinstance(k, str) for k in skipped)
                or any(not isinstance(t, dict) or "stamp" not in t or not isinstance(t.get("asr", {}), dict)
                       for t in self.takes.values())):
            raise ValueError("此文件夹的录音记录格式不兼容，请选择其他文件夹")
        self.skipped = set(skipped)
        for take in self.takes.values():
            if take.get("asr", {}).get("status") == "pending":
                take["asr"] = {"status": "unknown"}

    def prepare(self):
        self.path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=self.path):
            pass
        for name in ("_old", "_orig"):
            directory = self.path / name
            directory.mkdir(exist_ok=True)
            with tempfile.TemporaryFile(dir=directory):
                pass

    def save_state(self):
        write_json(self.path / "takes.json", self.takes)
        write_json(self.path / "skipped.json", sorted(self.skipped))

    def save_model(self, model):
        write_json(self.path / CHOICE_FILE, {"model": model})


class RecordingFolders:
    def __init__(self, initial):
        self.preference = initial / ".kelongyin-output.json"
        self.opened = {}
        try:
            preference = read_json(self.preference, {})
            if isinstance(preference, dict) and preference.get("path"):
                previous = absolute_folder(preference["path"])
                if previous.is_dir():
                    self.active = self.open(previous)
                    return
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"之前的录音目录不可用：{exc}", flush=True)
        self.active = self.open(initial)

    def open(self, path):
        key = RecordingFolder.key_for(path)
        if key in self.opened:
            if not path.is_dir():
                raise FileNotFoundError("所选目录已移动或断开连接")
            folder = self.opened[key]
            folder.prepare()
            return folder
        folder = RecordingFolder(path)
        folder.prepare()
        self.opened[key] = folder
        return folder

    def select(self, value, model):
        path = absolute_folder(value)
        folder = self.open(path)
        if model:
            folder.save_model(model)
        write_json(self.preference, {"path": str(path)})
        self.active = folder
        return folder
