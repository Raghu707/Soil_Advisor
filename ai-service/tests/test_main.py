import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from rag import Passage


class MainApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_health_reports_gemini_configuration(self):
        with patch.object(main, "client", FakeClient("answer")):
            response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["provider"], "Gemini")
        self.assertIs(response.json()["llm_configured"], True)
        self.assertIs(response.json()["transcription_configured"], True)
        self.assertIn("knowledge_base", response.json())
        self.assertIn("semantic_indexed", response.json()["knowledge_base"])

    def test_chat_returns_model_answer(self):
        fake_client = FakeClient("Test soil advice.")
        passage = Passage(
            source="soil-guide.pdf",
            page=3,
            chunk=1,
            text="Use a soil test to guide lime applications.",
            score=1.2,
        )
        with (
            patch.object(main, "client", fake_client),
            patch.object(main, "retrieve", return_value=[passage]),
        ):
            response = self.client.post(
                "/api/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "How is my soil?"}
                    ],
                    "farm_profile": {
                        "original_question": "How is my soil?",
                        "location": "Bavaria",
                        "crop": "Wheat",
                        "land_size": "4 hectares",
                        "goal": "Improve soil health",
                        "name": "Anna",
                    },
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Test soil advice.")
        self.assertEqual(response.json()["model"], main.GEMINI_MODEL)
        self.assertTrue(response.json()["grounded"])
        self.assertEqual(
            response.json()["citations"],
            [{"document": "soil-guide.pdf", "page": 3}],
        )
        self.assertEqual(
            fake_client.aio.models.calls[0]["model"],
            main.GEMINI_MODEL,
        )
        prompt = fake_client.aio.models.calls[0]["contents"][-1].parts[0].text
        self.assertIn("Use a soil test to guide lime applications.", prompt)
        self.assertIn('"citation": 1, "document": "soil-guide.pdf", "page": 3', prompt)

    def test_greeting_skips_the_farm_intake(self):
        fake_client = FakeClient("Hello! How can I help?")
        with (
            patch.object(main, "client", fake_client),
            patch.object(main, "retrieve", return_value=[]),
        ):
            response = self.client.post(
                "/api/chat",
                json={"messages": [{"role": "user", "content": "Hi!"}]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Hello! How can I help?")
        self.assertFalse(response.json()["intake_active"])
        self.assertEqual(len(fake_client.aio.models.calls), 1)

    def test_agricultural_prompt_starts_the_five_question_intake(self):
        with (
            patch.object(main, "client", FakeClient("unused")),
            patch.object(main, "retrieve") as retrieve,
        ):
            response = self.client.post(
                "/api/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "What should I plant this season?"}
                    ]
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["intake_active"])
        self.assertEqual(response.json()["intake_stage"], 1)
        retrieve.assert_not_called()

    def test_agricultural_chat_collects_five_answers_then_personalizes_rag(self):
        fake_client = FakeClient("Hello Anna! Here is advice for your wheat.")
        passage = Passage(
            source="soil-guide.pdf",
            page=3,
            chunk=1,
            text="Use a soil test to guide lime applications.",
            score=1.2,
        )
        intake_answers = {}
        stage = 0
        messages = [
            {"role": "user", "content": "I have 4 hectares and need soil advice."}
        ]
        answers = ["Bavaria, Germany", "Wheat", "yes", "Improve soil health"]

        with (
            patch.object(main, "client", fake_client),
            patch.object(main, "retrieve", return_value=[passage]) as retrieve,
        ):
            response = self.client.post("/api/chat", json={"messages": messages})
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertTrue(body["intake_active"])
            self.assertEqual(body["intake_stage"], 1)
            self.assertIn("Question 1 of 5", body["answer"])
            intake_answers = body["intake_answers"]
            stage = body["intake_stage"]

            for index, answer in enumerate(answers):
                messages = [{"role": "user", "content": answer}]
                response = self.client.post(
                    "/api/chat",
                    json={
                        "messages": messages,
                        "intake_stage": stage,
                        "intake_answers": intake_answers,
                    },
                )
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertTrue(body["intake_active"])
                if index == 1:
                    self.assertIn("I noted 4 hectares", body["answer"])
                intake_answers = body["intake_answers"]
                stage = body["intake_stage"]

            self.assertEqual(stage, 5)
            self.assertIn("Question 5 of 5", body["answer"])
            response = self.client.post(
                "/api/chat",
                json={
                    "messages": [{"role": "user", "content": "Anna"}],
                    "intake_stage": stage,
                    "intake_answers": intake_answers,
                },
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertFalse(result["intake_active"])
        self.assertEqual(result["farm_profile"]["name"], "Anna")
        self.assertEqual(result["farm_profile"]["crop"], "Wheat")
        self.assertEqual(result["farm_profile"]["land_size"], "4 hectares")
        self.assertTrue(result["grounded"])
        self.assertEqual(
            result["citations"],
            [{"document": "soil-guide.pdf", "page": 3}],
        )
        self.assertEqual(len(fake_client.aio.models.calls), 1)
        self.assertIn(
            "Start by greeting the user with their preferred name",
            fake_client.aio.models.calls[0]["config"].system_instruction,
        )
        prompt = fake_client.aio.models.calls[0]["contents"][-1].parts[0].text
        self.assertIn("Original agricultural question:", prompt)
        self.assertIn('"name": "Anna"', prompt)
        self.assertIn("soil advice", retrieve.call_args.args[0])

    def test_chat_uses_general_gemini_answer_when_the_library_has_no_match(self):
        fake_client = FakeClient("General soil advice.")
        with (
            patch.object(main, "client", fake_client),
            patch.object(main, "retrieve", return_value=[]),
        ):
            response = self.client.post(
                "/api/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "Uncovered topic"}
                    ]
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "General soil advice.")
        self.assertFalse(response.json()["grounded"])
        self.assertEqual(response.json()["citations"], [])
        self.assertEqual(len(fake_client.aio.models.calls), 1)
        prompt = fake_client.aio.models.calls[0]
        self.assertIn(
            "No relevant local reference passage matched",
            prompt["config"].system_instruction,
        )
        self.assertEqual(
            prompt["contents"][-1].parts[0].text,
            "Uncovered topic",
        )

    def test_transcribe_returns_gemini_transcript(self):
        fake_client = FakeClient("My wheat is wilting.")
        with patch.object(main, "client", fake_client):
            response = self.client.post(
                "/api/transcribe",
                files={
                    "file": ("question.webm", b"audio bytes", "audio/webm")
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["transcript"], "My wheat is wilting.")
        parts = fake_client.aio.models.calls[0]["contents"][0].parts
        self.assertEqual(parts[1].inline_data.mime_type, "audio/webm")

    def test_chat_and_transcription_explain_missing_gemini_key(self):
        with patch.object(main, "client", None):
            chat_response = self.client.post(
                "/api/chat",
                json={"messages": [{"role": "user", "content": "Hello"}]},
            )
            transcription_response = self.client.post(
                "/api/transcribe",
                files={
                    "file": ("question.webm", b"audio bytes", "audio/webm")
                },
            )

        self.assertEqual(chat_response.status_code, 503)
        self.assertEqual(transcription_response.status_code, 503)

    def test_transcribe_rejects_non_audio_uploads(self):
        with patch.object(main, "client", FakeClient("unused")):
            response = self.client.post(
                "/api/transcribe",
                files={"file": ("question.txt", b"not audio", "text/plain")},
            )

        self.assertEqual(response.status_code, 415)


class FakeModels:
    def __init__(self, text):
        self.text = text
        self.calls = []

    async def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text)


class FakeClient:
    def __init__(self, text):
        models = FakeModels(text)
        self.aio = SimpleNamespace(models=models)
