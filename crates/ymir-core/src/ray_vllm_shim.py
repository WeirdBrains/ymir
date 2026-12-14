# Written by Ymir for pooled models (vllm-ray); on PYTHONPATH of the group's Ray and vLLM only.
#
# vLLM's Ray executor (RayExecutorV2, vLLM 0.34) starts rank 0's torch.distributed TCPStore on
# port 0: a random port on all interfaces, outside the firewalled Ray ranges, so Ymir's listener
# check refuses the group (found on the spark-1/spark-2 run, 2026-11-29). This takes that port from
# VLLM_PORT like vLLM's other internal ports (Ymir sets it inside the firewalled range).
# Inert without VLLM_PORT, and when vLLM no longer has the method it replaces.
import importlib.abc
import importlib.util
import os
import sys

_TARGET = "vllm.v1.executor.ray_executor_v2"


def _patch(m):
    cls = getattr(m, "RayWorkerProc", None)
    if cls is None or not hasattr(cls, "create_dist_init_method"):
        return
    from torch.distributed import TCPStore

    from vllm.utils.network_utils import get_distributed_init_method, get_open_port

    def create_dist_init_method(self):
        host = m.ray.util.get_node_ip_address()
        store = TCPStore(
            host_name=host,
            port=get_open_port(),
            world_size=self._parallel_config.world_size,
            is_master=True,
            wait_for_workers=False,
            multi_tenant=True,
        )
        self._dist_init_store = store
        return get_distributed_init_method(host, store.port)

    cls.create_dist_init_method = create_dist_init_method


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            try:
                _patch(module)
            except Exception as e:  # never break vLLM's import over the port
                print(f"ymir vllm shim: not applied: {e}", file=sys.stderr)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("VLLM_PORT"):
    sys.meta_path.insert(0, _Finder())
