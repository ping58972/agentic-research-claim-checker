import unittest
from claim_checker import Retriever, dataset
from agent_runtime import ToolError

class RetrievalTests(unittest.TestCase):
    def test_stable_page_ids_and_unopened_citation(self):
        question, _, pages, *_ = dataset(0)
        index = Retriever(pages)
        candidates = index.search(question)["pages"]
        self.assertEqual(len(candidates), 4)
        self.assertIn(candidates[0]["id"], {"report-alder@2", "report-weir@4"})
        with self.assertRaises(ToolError):
            index.finish("supported", [candidates[0]["id"]], "Page was never opened")

    def test_mixed_requires_distinct_opened_measurements(self):
        question, _, pages, *_ = dataset(2)
        index = Retriever(pages)
        index.search(question)
        index.read_page("report-alder@2")
        with self.assertRaises(ToolError):
            index.finish("mixed", ["report-alder@2"], "Only one measurement read")
