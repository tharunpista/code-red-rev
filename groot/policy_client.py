"""GR00T N1.6 client for G1 + Inspire. Importable from isaac62: numpy, scipy and the vendored zmq/msgpack.

Inside the Isaac process, import AFTER AppLauncher has started:
    sys.path.append("/path/to/code-red-rev/groot")
    from policy_client import PolicyClient, INSTRUCTIONS
    client = PolicyClient()
    chunk = client.get_action(read_state(env)[i].cpu().numpy(),                    # (38,), sim/common.py
                              cam.data.output["rgb"].torch[i, ..., :3].cpu().numpy(),  # (256,256,3) uint8
                              INSTRUCTIONS["stack"])                              # -> (16,38) at 20 Hz
Each row is an absolute env-frame action: apply rows in order with env.step, then query again.
The camera and scene must be the ones in sim/expert.py (CAMERA_* below).

python policy_client.py --self-test      (isaac62 python; starts fake_server.py with the N1.6 venv)
Paths: GROOT_REPO (Isaac-GR00T checkout), GROOT_PYTHON (N1.6 venv python), GROOT_PYLIBS (vendored zmq/msgpack).
Defaults sit in the workspace dir next to this project's parent: ../robotics/ (see ROBOTICS below).
"""

import io
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROBOTICS = HERE.parents[1] / "robotics"  # workspace holding Isaac-GR00T, the N1.6 venv and the bridge pylibs
GROOT_REPO = Path(os.environ.get("GROOT_REPO", ROBOTICS / "Isaac-GR00T"))
GROOT_PYTHON = os.environ.get("GROOT_PYTHON", str(ROBOTICS / "groot-n16-venv/bin/python"))
GROOT_PYLIBS = Path(os.environ.get("GROOT_PYLIBS", ROBOTICS / "code_red/groot_bridge/pylibs"))
sys.path.append(str(HERE))
try:
    import msgpack
    import zmq
except ImportError:  # appended, not prepended, so Kit keeps its own copies of shared libraries
    if not GROOT_PYLIBS.is_dir():
        raise ImportError(f"msgpack/pyzmq not importable and GROOT_PYLIBS is not a directory: {GROOT_PYLIBS}") from None
    sys.path.append(str(GROOT_PYLIBS))
    import msgpack
    import zmq

from validate_dataset import HORIZON, SLICES, pack42, unpack42  # the training conversions

# Copied from sim/expert.py, which cannot be imported (it runs on import); --self-test checks they still match.
INSTRUCTIONS = {"sort": "sort each cube into the bin of its colour", "stack": "stack the red, blue and yellow cubes"}
CAMERA_SIZE, CAMERA_FOCAL, CAMERA_CLIP = 256, 18.0, (0.05, 5.0)
CAMERA_EYE, CAMERA_TARGET = (0.0, 0.1, 1.8), (0.0, 0.32, 0.98)  # relative to env origin
LANGUAGE_KEY = "annotation.human.task_description"


def to_observation(state38, frame, instruction):
    state = np.asarray(state38, dtype=np.float32)
    frame = np.asarray(frame)
    if state.shape != (38,) or not np.isfinite(state).all():
        raise ValueError(f"state must be 38 finite values, got shape {state.shape}")
    for i in (3, 10):  # scipy would silently renormalise, hiding a wrong layout
        if abs(np.linalg.norm(state[i:i + 4]) - 1) > 1e-2:
            raise ValueError(f"state[{i}:{i + 4}] is not a unit quaternion")
    if frame.shape != (CAMERA_SIZE, CAMERA_SIZE, 3) or frame.dtype != np.uint8:
        raise ValueError(f"frame must be uint8 (256,256,3), got {frame.dtype} {frame.shape}")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    s42 = pack42(state)[0]
    return {
        "video": {"ego_view": frame[None, None]},
        "state": {k: s42[a:b][None, None] for k, (a, b) in SLICES.items()},
        "language": {LANGUAGE_KEY: [[instruction.strip()]]},
    }


def from_action(action):
    """Server's {key: (1,16,d)} -> (16,38). Refuses anything that must not reach the robot."""
    for k, (a, b) in SLICES.items():
        if k not in action or action[k].shape != (1, HORIZON, b - a):
            raise ValueError(f"bad action '{k}': {getattr(action.get(k), 'shape', 'missing')}")
    a42 = np.concatenate([action[k][0] for k in SLICES], axis=1)
    if not np.isfinite(a42).all():
        raise ValueError("action has NaN/Inf")
    for i in (0, 9):
        if np.linalg.norm(np.cross(a42[:, i + 3:i + 6], a42[:, i + 6:i + 9]), axis=1).min() < 1e-3:
            raise ValueError("action has a degenerate rot6d")
    return unpack42(a42)


def _encode(value):
    if not isinstance(value, np.ndarray):
        raise TypeError(f"cannot send {type(value).__name__}")
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return {"__ndarray_class__": True, "as_npy": buffer.getvalue()}


def _decode(obj):
    if "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    if "__ModalityConfig_class__" in obj:
        return obj["as_json"]
    return obj


class PolicyClient:
    """Fresh socket per request, so a timeout cannot wedge the next one."""

    def __init__(self, host="127.0.0.1", port=5555, timeout_ms=60000):
        self.address, self.timeout_ms = f"tcp://{host}:{port}", timeout_ms
        self.context = zmq.Context()
        config = self._request("get_modality_config")
        want = {"video": ["ego_view"], "state": list(SLICES), "action": list(SLICES), "language": [LANGUAGE_KEY]}
        got = {m: config.get(m, {}).get("modality_keys") for m in want}
        if got != want or len(config["action"]["delta_indices"]) != HORIZON:
            raise RuntimeError(f"server is not serving the G1 Inspire checkpoint: {got}")

    def close(self):
        self.context.term()

    def _request(self, endpoint, data=None):
        payload = msgpack.packb({"endpoint": endpoint, "data": data or {}}, default=_encode)
        with self.context.socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
            socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            socket.connect(self.address)
            try:
                socket.send(payload)
                response = msgpack.unpackb(socket.recv(), object_hook=_decode)
            except zmq.Again as exc:
                raise TimeoutError(f"no reply from {self.address} in {self.timeout_ms} ms") from exc
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GR00T server: {response['error']}")
        return response

    def get_action(self, state38, frame, instruction):
        data = {"observation": to_observation(state38, frame, instruction), "options": None}
        action, _info = self._request("get_action", data)
        return from_action(action)


def self_test():
    import re
    import socket
    import subprocess

    from scipy.spatial.transform import Rotation

    for what, path in (("GROOT_REPO (Isaac-GR00T checkout)", GROOT_REPO), ("GROOT_PYTHON (N1.6 venv python)", Path(GROOT_PYTHON))):
        if not path.exists():
            sys.exit(f"policy_client: {what} not found: {path}\nSet the environment variable to the correct path.")

    expert = (HERE.parent / "sim/expert.py").read_text()
    for text in INSTRUCTIONS.values():
        assert f'"{text}"' in expert, f"instruction drifted from sim/expert.py: {text}"
    view = re.search(r"set_world_poses_from_view\(origin \+ T\(\((.*?)\)\)\.to\(dev\), origin \+ T\(\((.*?)\)\)\.to\(dev\)\)", expert)
    assert tuple(map(float, view[1].split(","))) == CAMERA_EYE and tuple(map(float, view[2].split(","))) == CAMERA_TARGET
    assert f"height={CAMERA_SIZE}, width={CAMERA_SIZE}" in expert
    assert f"focal_length={CAMERA_FOCAL}, clipping_range={CAMERA_CLIP}" in expert

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "PYTHONPATH": str(GROOT_REPO), "PYTHONDONTWRITEBYTECODE": "1",
           "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    server = subprocess.Popen([GROOT_PYTHON, str(HERE / "fake_server.py"), str(port)], env=env)
    try:
        client = PolicyClient(port=port, timeout_ms=120000)
        quat = Rotation.random(2, random_state=0).as_quat()
        hands = np.linspace(-1, 1, 24)
        state = np.r_[0.1, 0.2, 1.0, quat[0], -0.1, 0.3, 1.1, quat[1], hands].astype(np.float32)
        frame = np.zeros((256, 256, 3), np.uint8)
        chunk = client.get_action(state, frame, INSTRUCTIONS["stack"])
        assert chunk.shape == (16, 38) and chunk.dtype == np.float32
        for i in (3, 10):  # q and -q are the same rotation
            assert np.allclose(np.abs(chunk[:, i:i + 4] @ state[i:i + 4]), 1, atol=1e-5)
        rest = np.delete(np.arange(38), np.r_[3:7, 10:14, 14])
        assert np.allclose(chunk[:, rest], state[rest], atol=1e-6)
        assert np.allclose(chunk[:, 14], state[14] + np.arange(16)), "chunk steps out of order"
        print("PASS round trip through GR00T's server and observation validator")

        bad_quat = state.copy()
        bad_quat[3:7] = 0
        for name, args, error in (
                ("frame size", (state, frame[:128], "x"), ValueError),
                ("float frame", (state, frame.astype(np.float32), "x"), ValueError),
                ("quat", (bad_quat, frame, "x"), ValueError),
                ("state dim", (state[:37], frame, "x"), ValueError),
                ("NaN action", (state, frame, "nan"), ValueError),
                ("zero rot6d", (state, frame, "zero"), ValueError),
                ("server error", (state, frame, "fail"), RuntimeError)):
            try:
                client.get_action(*args)
            except error:
                print("PASS rejected:", name)
                continue
            raise AssertionError(f"accepted: {name}")
        client.close()
    finally:
        server.terminate()
        server.wait(timeout=30)
    print("self-test OK")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        sys.exit(__doc__)
    self_test()
