# dsv41 (runtime variant): Morrowmake host-staged POSIX /dev/shm all-reduce (zero PCIe BAR1 P2P).
import importlib.util
import os
import sys

import torch

from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger

logger = init_logger("vllm.dsv41_host_shm")

HOST_SHM_PATH = os.environ.get("DSV41_HOST_SHM_PY", "/opt/ds41-patches/host_shm_all_reduce.py")


def _load_hostshm_mod():
    mod = sys.modules.get("_dsv41_hostshm_impl")
    if mod is None:
        spec = importlib.util.spec_from_file_location("_dsv41_hostshm_impl", HOST_SHM_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_dsv41_hostshm_impl"] = mod
        spec.loader.exec_module(mod)
    return mod


_ORIG_AR = CudaCommunicator.__dict__.get("_dsv41_hostshm_orig_ar") or CudaCommunicator.all_reduce
CudaCommunicator._dsv41_hostshm_orig_ar = _ORIG_AR
_ORIG_DESTROY = CudaCommunicator.__dict__.get("_dsv41_hostshm_orig_destroy") or CudaCommunicator.destroy
CudaCommunicator._dsv41_hostshm_orig_destroy = _ORIG_DESTROY


def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
    comm = getattr(self, "hostshm_comm", None)
    if comm is not None and comm.should_host_ar(input_):
        out = comm.host_all_reduce(input_)
        assert out is not None
        return out
    return _ORIG_AR(self, input_)


def destroy(self):
    comm = getattr(self, "hostshm_comm", None)
    if comm is not None:
        comm.close()
        self.hostshm_comm = None
    return _ORIG_DESTROY(self)


def _setup_and_verify() -> None:
    if os.environ.get("VLLM_HOST_ALLREDUCE", "1") != "1":
        logger.info("dsv41_host_shm: VLLM_HOST_ALLREDUCE!=1; skipping")
        return
    tp = get_tp_group()
    if tp.world_size <= 1:
        return
    dc = tp.device_communicator
    if getattr(dc, "hostshm_comm", None) is not None:
        return
    impl = _load_hostshm_mod()
    max_sz = int(os.environ.get("VLLM_HOST_ALLREDUCE_MAX_SIZE", str(impl.DEFAULT_HOST_CAP)))
    comm = impl.HostShmAllreduce(group=tp.cpu_group, device=tp.device, max_size=max_sz)
    if comm.disabled:
        raise RuntimeError("dsv41_host_shm: HostShmAllreduce disabled during setup")

    max_rel = 0.0
    for rows in (1, 6, 12, 48):
        g = torch.Generator(device="cuda").manual_seed(7171 + comm.rank * 31 + rows)
        x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="cuda", generator=g)
        assert comm.should_host_ar(x), f"should_host_ar False for rows={rows}"
        y_shm = comm.host_all_reduce(x)
        y_ref = _ORIG_AR(dc, x.clone())
        torch.cuda.synchronize()
        diff = float((y_shm.float() - y_ref.float()).abs().max())
        scale = max(1.0, float(y_ref.float().abs().max()))
        rel = diff / scale
        max_rel = max(max_rel, rel)
        if rel > 0.02 or any(comm.error_flags()):
            raise RuntimeError(
                f"dsv41_host_shm startup check FAILED at rows={rows}: diff={diff} scale={scale} flags={comm.error_flags()}"
            )
    dc.hostshm_comm = comm
    logger.info(
        "dsv41_host_shm: active & verified on rank %d/%d (max_size=%d B, max_rel_diff=%.5f)",
        comm.rank,
        comm.world_size,
        max_sz,
        max_rel,
    )


SETATTR = [
    {
        "target": "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator.all_reduce",
        "source": "dsv41_host_shm.all_reduce",
    },
    {
        "target": "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator.destroy",
        "source": "dsv41_host_shm.destroy",
    },
]

_setup_and_verify()
