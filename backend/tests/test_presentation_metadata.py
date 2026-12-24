import unittest
from backend.app.reliability.presentation import web_citation_index

class PresentationMetadataTests(unittest.TestCase):
    def test_only_actual_web_sources_are_mapped(self):
        rows = [
            {"id": "E01", "source": "04_business_strategy/book.pdf#page=91"},
            {"id": "E02", "url": "https://example.org/report"},
            {"id": "E03", "url": "https://unlisted.example/report"},
            {"id": "E04", "source": "javascript:alert(1)"},
            {"id": "wrong", "url": "https://example.org/report"},
            {"id": "E05", "url": "https://name:secret@example.org/report"},
        ]
        sources = [{"url": "https://example.org/report"}, {"url": "javascript:alert(1)"},
                   {"url": "https://name:secret@example.org/report"}]
        self.assertEqual(web_citation_index(rows, sources), {"E02": "https://example.org/report"})
        self.assertEqual(rows[0]["source"], "04_business_strategy/book.pdf#page=91")

    def test_legacy_or_missing_metadata(self):
        self.assertEqual(web_citation_index(None, None), {})
        self.assertEqual(web_citation_index([{"id": "E01", "url": "https://x.example/"}], []), {})

if __name__ == "__main__":
    unittest.main()
