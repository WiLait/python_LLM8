import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from evaluate import metrics
from ingest import load,split
from retrieve import Index


class SearchTests(unittest.TestCase):
    def test_staff(self):
        self.assertEqual(Index(load(),None,"guest").retrieve("вопрос",4)[0],[])

    def test_split(self):
        self.assertEqual(len(split(load(),600,100)),18)
        with self.assertRaises(ValueError):split(load(),100,100)

    def test_recall(self):
        result=metrics(dict(gold_docs=["A","B"],retrieved=[dict(doc_id="A")]*3),9)
        self.assertEqual(result["recall"],0.5)
        self.assertEqual(result["rr"],1)
