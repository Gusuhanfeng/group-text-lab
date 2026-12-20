import unittest
from bench import demo, evaluate


class Tests(unittest.TestCase):
    def test_parallel(self):
        a = evaluate(demo(), 3, 1)
        self.assertEqual(a, evaluate(demo(), 3, 3))
        self.assertEqual(len(a), 12)
        self.assertEqual(a[0]["balanced_accuracy"], 1.)

    def test_invalid(self):
        for rows in [[], demo()[:3], [("hello", "a", str(i)) for i in range(8)],
                     demo() + [("", "b", "6")], demo() + [("hello", "new", "1")]]:
            with self.assertRaises(ValueError):
                evaluate(rows)
