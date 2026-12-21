"""Who may share a pool, and the precision and optimizer the pool then trains with."""
import unittest

from crowdgpt_server.pools.compat import Compatibility, autocast_rank, backend_forces_fp32, norm_opt

ADA = {"backend": "cuda", "bs": 3, "autocast": "bf16", "optim": "adamw8bit", "gpu": "RTX 4090", "compute_cap": "sm_89"}
AMPERE = {**ADA, "gpu": "RTX 3090", "compute_cap": "sm_86"}


def _compat(bf16="arch", version="v1.6", **hardware):
    return Compatibility(hardware, bf16=bf16, model_version=version)


def _pool(compat, *clients, **extra):
    return {"clients": list(clients), "hardware_sig": compat.signature(clients[0]), **extra}


class SignatureTest(unittest.TestCase):
    def test_batch_size_is_bucketed_on_the_declared_value(self):
        sig = _compat(a={**ADA, "bs": 3, "bs_declared": 9}).signature("a")
        self.assertEqual(sig, ("CUDA", 8, "bf16", "adamw8bit", "ada", "4090", "sm_89", True, None))

    def test_v17_adds_the_deltanet_kernel(self):
        self.assertEqual(_compat(version="v1.7", a={**ADA, "deltanet_kernel": "FLA"}).signature("a")[9], "fla")

    def test_hardware_reported_later_is_seen(self):
        hardware = {}
        compat = Compatibility(hardware, bf16="arch", model_version="v1.6")
        hardware["a"] = ADA
        self.assertEqual(compat.signature("a")[0], "CUDA")


class CompatibleTest(unittest.TestCase):
    def test_bf16_mixes_generations_only_when_the_policy_or_a_fallback_allows_it(self):
        for policy, expected in (("arch", False), ("strict", False), ("on", True), ("off", True)):
            compat = _compat(policy, a=ADA, b=AMPERE)
            a, b = compat.signature("a"), compat.signature("b")
            self.assertEqual(compat.compatible(a, b), expected, policy)
            self.assertTrue(compat.compatible(a, b, allow_fallback=True), policy)


class TargetTest(unittest.TestCase):
    def test_mixed_generations_train_in_fp32(self):
        compat = _compat(a=ADA, b=AMPERE, c=dict(ADA))
        self.assertEqual(compat.target_autocast(_pool(compat, "a", "b")), "fp32")
        self.assertEqual(compat.target_autocast(_pool(compat, "a", "c")), "bf16")

    def test_the_weakest_member_decides_the_optimizer(self):
        compat = _compat(a=ADA, b={**ADA, "optim_can_8bit": False}, c=dict(ADA))
        self.assertEqual(compat.target_optimizer(_pool(compat, "a", "b")), "adamw_fp32")
        self.assertEqual(compat.target_optimizer(_pool(compat, "a", "c")), "adamw8bit")

    def test_a_solo_power_user_keeps_its_own_optimizer(self):
        compat = _compat(a={**ADA, "optim": "adamw", "optim_can_8bit": True})
        self.assertEqual(compat.target_optimizer(_pool(compat, "a", power=True)), "adamw_fp32")


class HelpersTest(unittest.TestCase):
    def test_optimizer_aliases(self):
        self.assertEqual([norm_opt(o) for o in ("adamw", "8bit", None, "sgd")], ["adamw_fp32", "adamw8bit", "any", "sgd"])

    def test_fp32_ranks_first(self):
        self.assertEqual([autocast_rank(("CUDA", 1, ac)) for ac in ("fp32", "bf16", "any")], [0, 1, 2])
        self.assertEqual(autocast_rank({"hardware_sig": None}), 2)

    def test_webgpu_and_directml_force_fp32(self):
        self.assertEqual([backend_forces_fp32(b) for b in ("WebGPU", "directml", "CUDA", None)], [True, True, False, False])


if __name__ == "__main__":
    unittest.main()
