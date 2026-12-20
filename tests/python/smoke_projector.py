"""Test the TP3 projector selection rules without a GPU or model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from smoke_auth import DEFAULT_SERVER, load_server

server = load_server(DEFAULT_SERVER)
with TemporaryDirectory() as tmp, patch.dict("os.environ", HOME=tmp):
    home = Path(tmp) / "models"
    home.mkdir()
    model = str(Path(tmp) / "NemoChonk-Test-MXFP4.gguf")
    name = "mmproj-NemoChonk-Test-BF16.gguf"
    assert server.tp3_projector(model, "auto") is None
    (home / name).touch()
    assert server.tp3_projector(model, "auto") == str(home / name)
    (Path(tmp) / name).touch()
    assert server.tp3_projector(model, None) == str(Path(tmp) / name)
    assert server.tp3_projector(model, "0") is None
    assert server.tp3_projector(model, "/tmp/explicit.gguf") == "/tmp/explicit.gguf"
    assert server.tp3_projector("Other-MXFP4.gguf", "auto") is None
    assert server.tp3_projector("NemoChonk-Test-F16.gguf", "auto") is None
print("PASS matching, precedence, override and text-only mode")
