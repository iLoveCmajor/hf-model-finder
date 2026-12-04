from pathlib import Path

import download


def test_download_refreshes_local_artifacts_from_the_pinned_revision(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    remote.mkdir()
    files = {"tokenizer.json": "tok", "onnx/model.onnx": "new", "onnx/model.onnx_data": "ext"}
    for name, content in files.items():
        path = remote / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)

    def list_files(*, repo_id, revision):
        assert (repo_id, revision) == ("org/model", "pinned")
        return list(files)

    def retrieve(*, repo_id, filename, revision):
        assert (repo_id, revision) == ("org/model", "pinned")
        return str(remote / filename)

    monkeypatch.setattr(download, "list_repo_files", list_files)
    monkeypatch.setattr(download, "hf_hub_download", retrieve)
    location = tmp_path / "local"
    model = location / "org" / "model"
    model.mkdir(parents=True)
    (model / "model.onnx").write_text("old")

    download.download("org/model", "pinned", dest=location)

    assert (model / "model.onnx").read_text() == "new"
    assert (model / "model.onnx_data").read_text() == "ext"
    assert (model / "tokenizer.json").read_text() == "tok"
    assert Path(remote / "onnx/model.onnx").read_text() == "new"
