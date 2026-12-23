"""Numerical checks of the published DCT structure equation."""

import math
import unittest

import torch

from dct_model import paper_structure_terms


class StructureFormulaTest(unittest.TestCase):
    def test_value_matches_hand_calculation(self):
        distances = torch.tensor([0.4, 0.8], dtype=torch.float64)
        similarities = torch.tensor([0.5, 0.75], dtype=torch.float64)
        a = 0.3
        expected = -(a * math.log(0.2) + (1 - a) * math.log(0.8)
                     + a * math.log(0.6) + (1 - a) * math.log(0.4)) / 2
        actual = paper_structure_terms(distances, similarities, a).mean()
        self.assertAlmostEqual(actual.item(), expected, places=14)

    def test_distance_gradient_matches_derivative(self):
        distances = torch.tensor([0.4, 0.8], dtype=torch.float64, requires_grad=True)
        similarities = torch.tensor([0.5, 0.75], dtype=torch.float64)
        a = 0.3
        paper_structure_terms(distances, similarities, a).mean().backward()
        expected = torch.tensor(
            [((-a / q) + (1 - a) / (1 - q)) * s / 2 for q, s in [(0.2, 0.5), (0.6, 0.75)]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(distances.grad, expected)

    def test_outside_domain_is_rejected(self):
        pairs = [(0.0, 1.0), (0.8, 0.0), (1.0, 1.0), (2.0, 0.6), (float("inf"), 1.0)]
        for distance, similarity in pairs:
            with self.subTest(distance=distance, similarity=similarity):
                with self.assertRaisesRegex(ValueError, r"0 < D\*S < 1"):
                    paper_structure_terms(torch.tensor([distance]), torch.tensor([similarity]), a=0.3)


if __name__ == "__main__":
    unittest.main()
