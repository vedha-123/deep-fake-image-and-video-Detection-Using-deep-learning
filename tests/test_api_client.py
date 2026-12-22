import unittest
from unittest.mock import patch

import requests

from api_client.client import ApiClientError, check_health


class ApiClientTests(unittest.TestCase):
    @patch(
        "api_client.client.requests.request",
        side_effect=requests.ConnectionError("connection refused"),
    )
    def test_connection_failure_gives_actionable_message(self, _request):
        with self.assertRaises(ApiClientError) as raised:
            check_health()

        self.assertIn("Start the FastAPI backend", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
