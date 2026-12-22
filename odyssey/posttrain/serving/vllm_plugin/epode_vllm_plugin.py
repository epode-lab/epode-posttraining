"""vLLM general plugin (2026-12-17): registers EpodeForCausalLM (module epode_vllm) in every vLLM process, so `vllm serve` can load Odyssey."""


def register():
    from vllm import ModelRegistry
    if "EpodeForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("EpodeForCausalLM", "epode_vllm:EpodeForCausalLM")
