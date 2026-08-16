import math
import unittest

from rstlib.experiments.emergent import _make_delay_batch, _torch


class RNNTaskBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            self.torch = _torch()
        except RuntimeError as exc:
            self.skipTest(str(exc))

    def test_kernel_memory_target_is_age_weighted_window(self) -> None:
        torch = self.torch
        device = torch.device("cpu")
        delay = 4
        x, y = _make_delay_batch(
            batch_size=3,
            seq_len=11,
            delay=delay,
            input_dim=2,
            device=device,
            seed=123,
            task_type="kernel_memory",
        )
        feature = torch.tanh(x[:, :, 0] + 0.5 * x[:, :, 1])
        expected = torch.zeros_like(y[:, :, 0])
        weights = torch.arange(delay, 0, -1, dtype=feature.dtype)
        for t in range(delay, x.shape[1]):
            expected[:, t] = (feature[:, t - delay:t] @ weights) / torch.linalg.vector_norm(weights)
        self.assertTrue(torch.allclose(y[:, :, 0], expected, atol=1e-6))

    def test_integrated_tanh_target_is_uniform_window(self) -> None:
        torch = self.torch
        device = torch.device("cpu")
        delay = 3
        x, y = _make_delay_batch(2, 9, delay, 2, device, 777, task_type="integrated_tanh")
        feature = torch.tanh(x[:, :, 0] + 0.5 * x[:, :, 1])
        expected = torch.zeros_like(y[:, :, 0])
        for t in range(delay, x.shape[1]):
            expected[:, t] = feature[:, t - delay:t].sum(dim=1) / math.sqrt(delay)
        self.assertTrue(torch.allclose(y[:, :, 0], expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
