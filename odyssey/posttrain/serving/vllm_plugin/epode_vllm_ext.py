"""epode_vllm_ext.py (2026-12-22): vLLM worker extension for RL weight sync (vllm serve ... --worker-extension-cls epode_vllm_ext.EpodeWeightSync,
VLLM_SERVER_DEV_MODE=1). POST /collective_rpc {"method": "epode_load", "args": [path]} runs epode_load on every worker: the file holds
{parameter name: tensor} with the checkpoints' names (a subset is fine, e.g. the trained trunk); each worker copies them into its model
through the Epode plugin's load_weights (expert tensors are sliced there under tensor / expert parallel). Returns the number of tensors
loaded and a checksum of the first one, so the caller can see that every worker took the update."""
import torch


class EpodeWeightSync:
    def _model(self):
        mr = self.model_runner
        return mr.get_model() if hasattr(mr, "get_model") else mr.model

    def epode_load(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        done = self._model().load_weights(iter(sd.items()))
        torch.cuda.synchronize()
        k = sorted(sd)[0]
        return dict(loaded=len(done), first=k, first_sum=float(sd[k].float().sum()))

    def epode_param_sum(self, name):
        p = dict(self._model().named_parameters())[name]
        return float(p.float().sum())
