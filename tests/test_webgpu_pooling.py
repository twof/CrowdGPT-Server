"""WebGPU browser clients pool apart and always train in fp32."""
import unittest

from crowdgpt_server.pools.compat import Compatibility, backend_forces_fp32


class WebGpuPoolingTest(unittest.TestCase):
    def test_webgpu_forces_fp32(self):
        self.assertTrue(backend_forces_fp32("WEBGPU"))
        self.assertTrue(backend_forces_fp32("directml"))
        self.assertFalse(backend_forces_fp32("CUDA"))

    def test_webgpu_pools_only_with_webgpu(self):
        hardware = {}
        compat = Compatibility(hardware, bf16="arch", model_version="v1.6")
        hardware["web:a"] = {
            "backend": "WEBGPU", "bs": 2, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "",
        }
        hardware["web:b"] = {
            "backend": "WEBGPU", "bs": 2, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "",
        }
        hardware["cuda:a"] = {
            "backend": "CUDA", "bs": 2, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "sm_89",
        }
        a = compat.signature("web:a")
        b = compat.signature("web:b")
        c = compat.signature("cuda:a")
        self.assertEqual(a[0], "WEBGPU")
        self.assertEqual(a[2], "fp32")
        self.assertTrue(compat.compatible(b, a))
        self.assertFalse(compat.compatible(c, a))


if __name__ == "__main__":
    unittest.main()
