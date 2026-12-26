import unittest
from scripts.compare_plans import indexed, microgrid, agriculture


class TestPairs(unittest.TestCase):
    def test_duplicate_id_even_with_same_length(self):
        with self.assertRaises(ValueError):
            indexed([{"id": "a"}, {"id": "a"}], "id", {"a", "b"})

    def test_extra_or_missing_id(self):
        for expected in [{"a", "b"}, {"b"}]:
            with self.assertRaises(ValueError):
                indexed([{"id": "a"}], "id", expected)

    def test_public_tables(self):
        gaps = microgrid()
        self.assertEqual(len(gaps), 334)
        self.assertAlmostEqual(sum(gaps), 512430.14, places=2)
        self.assertEqual(sum(v > 1e-6 for v in gaps), 317)
        paired = agriculture()
        self.assertEqual(len(paired), 3000)
        self.assertEqual(sum(v > 0 for v in paired), 2998)
        self.assertAlmostEqual(sum(paired)/3000, 73014.56, places=2)
