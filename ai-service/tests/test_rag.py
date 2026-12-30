import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document
from rag import (
    Passage,
    _split_text,
    _extract_pages,
    build_index,
    citations_for,
    index_stats,
    retrieve,
)


class RagIndexTests(unittest.TestCase):
    def test_empty_or_missing_index_has_no_retrieval_results(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "index.json"

            self.assertEqual(
                index_stats(index_path),
                {"documents": 0, "chunks": 0, "semantic_indexed": False},
            )
            self.assertEqual(retrieve("nitrogen fertilizer", index_path), [])

            index_path.write_text(
                json.dumps({"version": 1, "chunks": []}),
                encoding="utf-8",
            )
            self.assertEqual(retrieve("nitrogen fertilizer", index_path), [])

    def test_ingests_batch_of_markdown_and_text_documents(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            documents = root / "documents"
            nested_documents = documents / "Germany"
            nested_documents.mkdir(parents=True)
            (documents / "soil.md").write_text(
                "# Soil testing\n\nA soil test helps determine the correct lime "
                "application for acidic fields.",
                encoding="utf-8",
            )
            (nested_documents / "crops.txt").write_text(
                "Winter wheat cultivation uses nitrogen fertilizer according to "
                "crop demand and soil analysis.",
                encoding="utf-8",
            )
            index_path = root / "index.json"

            with patch("rag._build_semantic_index", return_value=None):
                result = build_index(documents, index_path)
            passages = retrieve("lime application acidic fields", index_path)

            self.assertEqual(result, {"documents": 2, "chunks": 2})
            self.assertEqual(
                index_stats(index_path),
                {"documents": 2, "chunks": 2, "semantic_indexed": False},
            )
            self.assertEqual(passages[0].source, "soil.md")
            self.assertIsNone(passages[0].page)

    def test_extracts_word_document_paragraphs_and_tables(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            document_path = Path(temporary_directory) / "guide.docx"
            document = Document()
            document.add_paragraph("Soil sampling guidance for Germany.")
            table = document.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Crop"
            table.cell(0, 1).text = "Winter wheat"
            document.save(document_path)

            pages = _extract_pages(document_path)

            self.assertIsNone(pages[0][0])
            self.assertIn("Soil sampling guidance for Germany.", pages[0][1])
            self.assertIn("Crop\tWinter wheat", pages[0][1])

    def test_extracts_pdf_pages_for_page_level_citations(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "soil-guide.pdf"
            pdf_path.write_bytes(b"test document placeholder")
            fake_reader = SimpleNamespace(
                pages=[
                    SimpleNamespace(extract_text=lambda: "Lime for acidic soil."),
                    SimpleNamespace(extract_text=lambda: "Test soil pH first."),
                ]
            )
            with patch("rag.PdfReader", return_value=fake_reader):
                pages = _extract_pages(pdf_path)

            self.assertEqual(
                pages,
                [
                    (1, "Lime for acidic soil."),
                    (2, "Test soil pH first."),
                ],
            )

    def test_retrieval_excludes_unrelated_material(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            documents = root / "documents"
            documents.mkdir()
            (documents / "nutrients.txt").write_text(
                "Nitrogen fertilizer for wheat depends on crop needs and a "
                "current soil analysis.",
                encoding="utf-8",
            )
            (documents / "irrigation.txt").write_text(
                "Tomato irrigation should account for rainfall and soil moisture.",
                encoding="utf-8",
            )
            index_path = root / "index.json"
            with patch("rag._build_semantic_index", return_value=None):
                build_index(documents, index_path)

            passages = retrieve("wheat nitrogen fertilizer", index_path)
            unrelated = retrieve("orange orchard pruning", index_path)

            self.assertEqual([passage.source for passage in passages], ["nutrients.txt"])
            self.assertEqual(unrelated, [])

    def test_hybrid_retrieval_fuses_semantic_and_bm25_rankings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "semantic_collection": "soiladvisor_test",
                        "chunks": [
                            {
                                "source": "wheat-guide.pdf",
                                "page": 4,
                                "chunk": 1,
                                "text": "Wheat needs nitrogen based on soil tests.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            semantic_matches = [
                Passage(
                    "wheat-guide.pdf",
                    4,
                    1,
                    "Wheat needs nitrogen based on soil tests.",
                    0.02,
                ),
                Passage(
                    "soil-water.pdf",
                    7,
                    2,
                    "Water availability affects crop growth.",
                    0.01,
                ),
            ]
            with patch("rag._retrieve_semantic", return_value=semantic_matches):
                passages = retrieve("nitrogen for wheat", index_path, top_k=3)

        self.assertEqual(
            [(passage.source, passage.page) for passage in passages],
            [("wheat-guide.pdf", 4), ("soil-water.pdf", 7)],
        )
        self.assertGreater(passages[0].score, passages[1].score)

    def test_semantic_retrieval_discards_weak_cosine_matches(self):
        collection = SimpleNamespace(
            count=lambda: 2,
            query=lambda **_: {
                "documents": [["Relevant soil result.", "Unrelated result."]],
                "metadatas": [
                    [
                        {"source": "soil.pdf", "page": 3, "chunk": 1},
                        {"source": "soil.pdf", "page": 4, "chunk": 2},
                    ]
                ],
                "distances": [[0.3, 0.6]],
            },
        )
        client = SimpleNamespace(
            get_collection=lambda **_: collection,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "chunks": [],
                        "semantic_collection": "soiladvisor_test",
                    }
                ),
                encoding="utf-8",
            )
            with patch("rag._chroma_client", return_value=client):
                passages = retrieve("soil question", index_path)

        self.assertEqual(
            [(passage.text, passage.source, passage.page) for passage in passages],
            [("Relevant soil result.", "soil.pdf", 3)],
        )

    def test_hybrid_retrieval_drops_chunks_with_only_one_query_term_match(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "index.json"
            index_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "semantic_collection": "soiladvisor_test",
                        "chunks": [
                            {
                                "source": "quantum.txt",
                                "page": None,
                                "chunk": 1,
                                "text": "Quantum soil.",
                            },
                            {
                                "source": "computing.txt",
                                "page": None,
                                "chunk": 1,
                                "text": "Computing agriculture.",
                            },
                            {
                                "source": "history.txt",
                                "page": None,
                                "chunk": 1,
                                "text": "History crops.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with patch("rag._retrieve_semantic", return_value=[]):
                passages = retrieve("quantum computing history", index_path)

        self.assertEqual(passages, [])

    def test_hybrid_retrieval_requires_a_rare_query_anchor_for_keyword_matches(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "index.json"
            chunks = [
                {
                    "source": f"common-{index}.txt",
                    "page": None,
                    "chunk": 1,
                    "text": "Agronomy computing.",
                }
                for index in range(100)
            ]
            chunks.extend(
                [
                    {
                        "source": "quantum.txt",
                        "page": None,
                        "chunk": 1,
                        "text": "Quantum soil.",
                    },
                    {
                        "source": "history.txt",
                        "page": None,
                        "chunk": 1,
                        "text": "History crops.",
                    },
                ]
            )
            index_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "semantic_collection": "soiladvisor_test",
                        "chunks": chunks,
                    }
                ),
                encoding="utf-8",
            )
            with patch("rag._retrieve_semantic", return_value=[]):
                passages = retrieve(
                    "quantum history agronomy computing",
                    index_path,
                )

        self.assertEqual(passages, [])

    def test_chunking_keeps_passages_bounded_and_overlapping(self):
        text = "agronomy " * 500

        chunks = _split_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1200 for chunk in chunks))
        self.assertIn(chunks[0][-80:], chunks[1])

    def test_citations_deduplicate_document_page_pairs(self):
        passages = [
            Passage("guide.pdf", 2, 1, "First excerpt.", 1.0),
            Passage("guide.pdf", 2, 2, "Second excerpt.", 0.8),
            Passage("guide.pdf", 3, 3, "Another page.", 0.6),
            Passage("notes.md", None, 1, "Text source.", 0.5),
        ]

        self.assertEqual(
            citations_for(passages),
            [
                {"document": "guide.pdf", "page": 2},
                {"document": "guide.pdf", "page": 3},
                {"document": "notes.md", "page": None},
            ],
        )
