"""XPU clients send no compute cap; the server must infer one so bf16 XPU pools can form."""

import unittest

from crowdgpt_server.pools.compat import Compatibility
from crowdgpt_server.pools.gpu import infer_compute_cap, infer_xpu_family


def _compat(bf16):
    return Compatibility({}, bf16=bf16, model_version="v1.6")


def _xpu(compat, key, gpu):
    compat.hardware[key] = {
        "backend": "XPU", "bs": 8, "autocast": "bf16", "optim": "adamw", "gpu": gpu,
        "compute_cap": infer_compute_cap(gpu, "XPU"),
    }
    return compat.signature(key)


class XpuPoolingTest(unittest.TestCase):
    def test_family_inference(self):
        f = infer_xpu_family
        self.assertEqual(f("Intel(R) Arc(TM) A770 Graphics"), "xe_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) A370M Graphics"), "xe_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) Pro A60 Graphics"), "xe_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) B580 Graphics"), "xe2_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) Pro B60 Graphics"), "xe2_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) 140V GPU (16GB)"), "xe2_lpg")
        self.assertEqual(f("Intel(R) Arc(TM) Graphics"), "xe_lpg")
        self.assertEqual(f("Intel(R) Data Center GPU Max 1550"), "xe_hpc")
        self.assertEqual(f(""), "xpu_unknown")

    def test_same_generation_xpus_share_bf16_pool(self):
        for mode in ("arch", "strict"):
            compat = _compat(mode)
            a = _xpu(compat, "ip:a", "Intel(R) Arc(TM) A770 Graphics")
            b = _xpu(compat, "ip:b", "Intel(R) Arc(TM) A770 Graphics")
            self.assertTrue(compat.compatible(b, a), mode)

    def test_directml_name_does_not_enter_matchmaking(self):
        compat = _compat("arch")
        for gpu in ("AMD Radeon RX 7900 XTX", "NVIDIA GeForce RTX 4070"):
            self.assertEqual(infer_compute_cap(gpu, "DIRECTML"), "")
        compat.hardware["ip:dml"] = {
            "backend": "DIRECTML", "bs": 8, "autocast": "fp32", "optim": "adamw",
            "gpu": "AMD Radeon RX 7900 XTX", "compute_cap": "",
        }
        sig = compat.signature("ip:dml")
        self.assertEqual(sig[4:7], ("unknown", "unknown", ""))

    def test_different_generations_stay_apart_in_arch_mode(self):
        compat = _compat("arch")
        a = _xpu(compat, "ip:a", "Intel(R) Arc(TM) A770 Graphics")
        b = _xpu(compat, "ip:b", "Intel(R) Arc(TM) B580 Graphics")
        self.assertFalse(compat.compatible(b, a))


if __name__ == "__main__":
    unittest.main()
