"""Remove local machine identifiers from public copies, preserving local evidence."""
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import struct
import zipfile

from _bootstrap import ROOT


SECRET_PATTERN = re.compile(rb"(?:hf_[A-Za-z0-9]{25,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)")
HOME_PATTERN = re.compile(r"(?i)(?:[A-Z]:[\\/]+Users[\\/]+[^\\/\s\"'<>]+|/(?:home|Users)/[^/\s\"'<>]+)")
HOST_PATTERN = re.compile(r"(?i)\b(?:DESKTOP|LAPTOP)-[A-Z0-9]{5,}\b")
TEXT_SUFFIXES = {".py", ".cu", ".json", ".toml", ".md", ".txt", ".xml", ".svg", ".ps1", ".csv"}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def packed_parts(path):
    with Path(path).open("rb") as stream:
        if stream.read(8) != b"TARC0001":
            raise ValueError("Unsupported packed model")
        size_bytes = stream.read(8)
        if len(size_bytes) != 8:
            raise ValueError("Truncated packed model")
        length = struct.unpack("<Q", size_bytes)[0]
        if length > 16 * 1024**2:
            raise ValueError("Unexpected packed header size")
        header = json.loads(stream.read(length))
        payload = stream.read()
    return header, payload


def inference_header_digest(header):
    return digest(canonical({key: header[key] for key in ["format_version", "architecture", "counts", "tensors"]}))


def sanitize_text(text, root=ROOT, home=None, hostname=None):
    home = Path.home() if home is None else Path(home)
    hostname = socket.gethostname() if hostname is None else hostname
    # Also handle JSON-escaped Windows paths in tracebacks and other text files.
    for path, replacement in [(str(root), "."), (str(home), "local-home")]:
        variants = {path, path.replace("\\", "/"), json.dumps(path)[1:-1]}
        for variant in sorted(variants, key=len, reverse=True):
            text = re.sub(re.escape(variant), lambda _: replacement, text, flags=re.IGNORECASE)
    text = HOME_PATTERN.sub("local-home", text)
    text = HOST_PATTERN.sub("local-host", text)
    if hostname:
        text = re.sub(re.escape(hostname), "local-host", text, flags=re.IGNORECASE)
    text = re.sub(r'(\bhostname\s*=\s*)["\'][^"\']*["\']', r'\1"local-host"', text)
    return text


def sanitize_object(value, **kwargs):
    if isinstance(value, str):
        return sanitize_text(value, **kwargs)
    if isinstance(value, dict):
        return {sanitize_text(key, **kwargs): sanitize_object(item, **kwargs) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_object(item, **kwargs) for item in value]
    return value


def sanitized_file(payload, name):
    suffix = Path(name).suffix.lower()
    if suffix == ".json":
        original = json.loads(payload)
        sanitized = sanitize_object(original)
        return payload if sanitized == original else json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    if suffix in TEXT_SUFFIXES or Path(name).name.startswith("LICENSE"):
        return sanitize_text(payload.decode("utf-8")).encode("utf-8")
    return payload


def assert_public_safe(payload, name):
    if SECRET_PATTERN.search(payload):
        raise ValueError(f"Credential-like material found in {name}; refusing to package")
    text = payload.decode("utf-8", errors="replace").replace("\\\\", "\\")
    identifiers = [Path.home().name, socket.gethostname()]
    if HOME_PATTERN.search(text) or HOST_PATTERN.search(text) or any(
        len(identifier) >= 4 and re.search(r"(?<![A-Za-z0-9_])" + re.escape(identifier) + r"(?![A-Za-z0-9_])", text, re.IGNORECASE)
        for identifier in identifiers
    ):
        raise ValueError(f"Local machine identifier found in {name}; refusing to package")


def scan_release(path):
    """Inspect text, packed headers, and all nested wheel/research archive members."""
    inspected = []

    def inspect(payload, name):
        suffix = Path(name).suffix.lower()
        if suffix in {".zip", ".whl"}:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                for member in archive.namelist():
                    if not member.endswith("/"):
                        inspect(archive.read(member), name + "!" + member)
        elif suffix == ".tarc":
            if payload[:8] != b"TARC0001":
                raise ValueError("Unsupported packed model")
            length = struct.unpack("<Q", payload[8:16])[0]
            assert_public_safe(payload[16:16 + length], name + "!header")
            inspected.append(name + "!header")
        elif suffix in TEXT_SUFFIXES or Path(name).name.startswith("LICENSE") or Path(name).name in {"METADATA", "WHEEL", "RECORD", ".gitattributes"}:
            assert_public_safe(payload, name)
            inspected.append(name)

    for file in sorted(Path(path).rglob("*")):
        if file.is_file():
            inspect(file.read_bytes(), file.relative_to(path).as_posix())
    return {"status": "passed", "inspected_metadata_and_text_members": len(inspected),
            "packed_header_scanned": True, "nested_archives_scanned": True}


def clean_packed_metadata(source, target):
    """Rewrite only metadata; copy the packed tensor payload byte for byte."""
    header, payload = packed_parts(source / "model.tarc")
    original_manifest = json.loads((source / "manifest.json").read_text())
    cleaned = sanitize_object(header)
    manifest = sanitize_object(original_manifest)
    if inference_header_digest(header) != inference_header_digest(cleaned):
        raise ValueError("Privacy cleanup changed tensor descriptors or architecture")
    encoded = canonical(cleaned)
    assert_public_safe(encoded, "model.tarc!header")
    (target / "model.tarc").write_bytes(b"TARC0001" + struct.pack("<Q", len(encoded)) + encoded + payload)
    model_size = (target / "model.tarc").stat().st_size
    manifest["file_sha256"] = digest((target / "model.tarc").read_bytes())
    manifest["storage"]["metadata_bytes_in_model_file"] = 16 + len(encoded)
    manifest["statistics"]["actual_model_file_size_bytes"] = model_size
    manifest["statistics"]["actual_model_file_bits_per_parameter"] = 8 * model_size / manifest["statistics"]["parameter_count"]
    (target / "manifest.json").write_bytes(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n")
    proof = {"source_model_sha256": digest((source / "model.tarc").read_bytes()),
             "released_model_sha256": manifest["file_sha256"],
             "tensor_payload_sha256": digest(payload), "tensor_payload_bytes": len(payload),
             "inference_header_sha256": inference_header_digest(header),
             "tensor_payload_byte_identical": packed_parts(target / "model.tarc")[1] == payload,
             "change": "Local absolute paths replaced with relative paths in metadata; all tensor bytes and descriptors preserved"}
    return manifest, proof
