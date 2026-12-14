"""Подготовка файлов из models/ для загрузки в ноутбуке."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def _require_files(paths):
    missing = [path.as_posix() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Запустите ноутбук из корня проекта с полным комплектом из README.md.\n"
            "Отсутствуют файлы:\n" + "\n".join(missing)
        )


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _prepare_file(parts, target, expected_hash):
    if len(parts) == 1:
        path = parts[0]
        if _sha256(path) != expected_hash:
            raise ValueError(f"Контрольная сумма {path} не совпадает с манифестом.")
        return path

    if target.is_file() and _sha256(target) == expected_hash:
        return target

    # В кэш попадает только полностью собранный и проверенный файл.
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        temporary = Path(staging) / target.name
        with temporary.open("wb") as output:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, output, length=1024 * 1024)
        if _sha256(temporary) != expected_hash:
            raise ValueError(f"Контрольная сумма собранного файла {target.name} не совпадает.")
        try:
            temporary.replace(target)
        except PermissionError:
            # Другое ядро могло уже собрать и открыть этот файл.
            if not target.is_file() or _sha256(target) != expected_hash:
                raise
    return target


def prepare_artifacts(train_from_scratch, classes):
    """Возвращает пути к языковым ресурсам и, при загрузке, к готовым моделям."""
    models = Path("models")
    manifest_path = models / "manifest.json"
    data_paths = [Path(name) for name in ("dataset.csv", "splits.csv", "legal_queries_ru_kz_100.csv")]
    _require_files([manifest_path, *data_paths])

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != 2 or manifest.get("classes") != classes:
        raise ValueError("Несовместимый манифест или порядок классов в models/manifest.json.")

    files = manifest["language_files"].copy()
    if not train_from_scratch:
        for name, expected_hash in manifest["data_sha256"].items():
            content = Path(name).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(content).hexdigest() != expected_hash:
                raise ValueError(f"{name} не соответствует комплекту models/.")
        files.update(manifest["model_files"])

    parts = {}
    for name, info in files.items():
        if "parts" in info:
            parts[name] = [models / f"{name}.part{i:02}" for i in range(1, info["parts"] + 1)]
        else:
            parts[name] = [models / name]
    _require_files(path for sources in parts.values() for path in sources)

    bundle_id = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    cache = Path(".cache/model_bundle") / bundle_id
    return {
        name: _prepare_file(parts[name], cache / name, info["sha256"])
        for name, info in files.items()
    }
