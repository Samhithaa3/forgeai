import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from forge import Model


class ModelRecoveryTests(unittest.TestCase):
    def test_retries_decoder_nesting_error_without_format_constraint(self):
        error = HTTPError("http://localhost",400,"Bad Request",{},io.BytesIO(b'input is nested more than 64 levels deep'))
        ok = io.BytesIO(json.dumps({"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}).encode())
        with patch("urllib.request.urlopen", side_effect=[error,ok]) as request:
            self.assertEqual(Model()("Return JSON","evidence"),"{}")
        first,second = [json.loads(call.args[0].data) for call in request.call_args_list]
        self.assertIn("response_format",first)
        self.assertNotIn("response_format",second)
        self.assertEqual(first["messages"],second["messages"])
