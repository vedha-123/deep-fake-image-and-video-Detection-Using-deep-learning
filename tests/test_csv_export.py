import csv
import io
import unittest

from components.pages import _csv_safe_filename


class CsvExportSafetyTests(unittest.TestCase):
    def test_formula_prefixes_are_neutralized(self):
        for prefix in ("=", "+", "-", "@"):
            with self.subTest(prefix=prefix):
                filename = f"{prefix}SUM(1,2).jpg"
                output = io.StringIO(newline="")
                csv.writer(output).writerow([_csv_safe_filename(filename)])

                exported = next(csv.reader(io.StringIO(output.getvalue())))[0]
                self.assertTrue(exported.startswith("'"))
                self.assertEqual(exported[1:], filename)

    def test_formula_prefix_after_leading_whitespace_is_neutralized(self):
        filename = "\t=1+1.jpg"
        self.assertEqual(_csv_safe_filename(filename), "'" + filename)

    def test_ordinary_filename_is_unchanged(self):
        filename = "sample-image.jpg"
        self.assertEqual(_csv_safe_filename(filename), filename)


if __name__ == "__main__":
    unittest.main()
