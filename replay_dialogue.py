"""Run three synthetic calls against one fresh temporary patient store, offline."""
import json
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, "tests")
from test_dialogue import Dialogues
from rxvoice.safety_gate import CallSession

rows = json.loads(Path("final-conversation.json").read_text())
case = Dialogues()
case.setUp()
try:
    for i, (text, expected, _, _, responses) in enumerate(rows):
        if i in (0, 5, 8):
            case.session = CallSession(authenticated=True, bound_patient_id="P-101")
            print()
        case.client.reset_mock()
        if responses:
            assert responses[0][0] == 200
            body = {"choices": [{"message": {"content": responses[0][2]}}]}
            reply = Mock(status_code=200, headers={}, content=json.dumps(body).encode())
            reply.json.return_value = body
            case.client.post.return_value = reply
        keyed = text.isdigit()
        answer = case.turn("" if keyed else text, key=text if keyed else None, remote=True)
        case.assertEqual(case.client.post.call_count, len(responses))
        case.assertEqual(answer.action, expected)
        print("Caller ", text)
        print("RxVoice", answer.response_text)
        if i >= 5:
            case.assertIsNone(case.session.active_offer)
    case.assertEqual(case._get_refills(case.store, "RX-4092"), 1)
    print("Verified all 11 turns and one completed refill.")
finally:
    case.doCleanups()
