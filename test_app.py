import unittest

from app import app, model


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_homepage_has_analyzer_and_examples(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Analyze text", response.data)
        self.assertIn(b"A welcoming message", response.data)

    def test_prediction_shows_all_categories_and_scores(self):
        response = self.client.post(
            "/predict",
            data={"tweet": "Everyone deserves respect, no matter where they come from."},
        )
        self.assertEqual(response.status_code, 200)
        for label in ("Hate speech", "Offensive language", "Neither"):
            self.assertIn(label.encode(), response.data)
        self.assertIn(b"Relative score by category", response.data)
        self.assertEqual(len(model.classes_), 3)

    def test_empty_and_overlong_text_are_rejected(self):
        empty_response = self.client.post("/predict", data={"tweet": "   "})
        long_response = self.client.post("/predict", data={"tweet": "x" * 501})
        self.assertEqual(empty_response.status_code, 400)
        self.assertIn(b"Enter some text", empty_response.data)
        self.assertEqual(long_response.status_code, 400)
        self.assertIn(b"500 characters or fewer", long_response.data)


if __name__ == "__main__":
    unittest.main()
