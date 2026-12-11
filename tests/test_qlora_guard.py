import platform

from ftlab.cloud.render import refuse_cloud_run, render_cloud_job
from ftlab.config import load_config
from ftlab.train.base import TrainRequest
from ftlab.train.qlora_backend import QloraBackend, darwin_guard_message


def test_darwin_guard_message():
    msg = darwin_guard_message()
    assert "CUDA" in msg
    assert "Darwin" in msg


def test_qlora_refuses_on_darwin(tmp_path):
    if platform.system() != "Darwin":
        return
    backend = QloraBackend()
    req = TrainRequest(
        run_id="t",
        model_id="x",
        data_dir=tmp_path,
        adapter_path=tmp_path / "a",
        rank=8,
        learning_rate=1e-5,
        iters=1,
        batch_size=1,
        num_layers=4,
        max_seq_length=128,
        seed=7,
    )
    result = backend.train(req)
    assert result.status == "refused"
    assert "CUDA" in result.detail


def test_cloud_run_refuses_on_darwin(tmp_path):
    cfg = load_config()
    path = render_cloud_job(cfg, out=tmp_path / "job.yaml")
    assert path.exists()
    result = refuse_cloud_run(cfg)
    if platform.system() == "Darwin":
        assert result["status"] == "refused"
        assert "Darwin" in result["reason"]
