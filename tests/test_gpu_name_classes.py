import unittest

from crowdgpt_server.pools.gpu import force_fp32_arch, gpu_arch_class, gpu_card_class


class GpuNameClassTest(unittest.TestCase):
    def assertClass(self, name, arch, forced):
        self.assertEqual(gpu_arch_class(name), arch, name)
        self.assertEqual(force_fp32_arch(name), forced, name)

    def test_rtx_pro_blackwell_is_blackwell_rtx(self):
        for name in (
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
            "NVIDIA RTX PRO 5000 Blackwell",
            "NVIDIA RTX PRO 4000 Blackwell",
        ):
            self.assertClass(name, "blackwell_rtx", False)

    def test_rtx_pro_card_class_keeps_the_model(self):
        self.assertEqual(gpu_card_class("NVIDIA RTX PRO 6000 Blackwell Server Edition"), "rtx pro 6000")
        self.assertEqual(gpu_card_class("NVIDIA RTX PRO 4000 Blackwell"), "rtx pro 4000")

    def test_plain_l4_name_is_ada(self):
        self.assertClass("NVIDIA L4", "ada", False)
        self.assertEqual(gpu_card_class("NVIDIA L4"), "l4")

    def test_other_6000_class_cards_unchanged(self):
        self.assertClass("NVIDIA RTX 6000 Ada Generation", "ada", False)
        self.assertClass("NVIDIA RTX A6000", "ampere", False)
        self.assertClass("Quadro RTX 6000", "turing", True)
        self.assertClass("NVIDIA GeForce RTX 5090", "blackwell_rtx", False)
        self.assertClass("NVIDIA GB10", "blackwell_dc", True)


if __name__ == "__main__":
    unittest.main()
