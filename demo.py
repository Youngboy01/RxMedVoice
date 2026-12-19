"""Replay frozen synthetic Gemini evidence through the current local decision engine."""
from pathlib import Path
import json
import sys
import time
from unittest.mock import Mock

sys.path.insert(0, "tests")
from test_safety_gates import _IsolatedStoreMixin
from rxvoice.nlu_extractor import HybridNLUExtractor, NeuralNLUExtractor, DeterministicNLUExtractor
from rxvoice.safety_gate import CallSession, process_caller_request

tmp, store = _IsolatedStoreMixin()._make_store()
model = NeuralNLUExtractor(gemini_api_key="offline", nvidia_api_key="")
client = Mock()
model._get_session = lambda: client
engine = HybridNLUExtractor(kg=store.kg, neural=model)
local = DeterministicNLUExtractor(kg=store.kg)


def turn(text, key=None, live_frame=False):
    print("Caller    ", text or "[keypad]", key or "")
    _, decision = process_caller_request(
        text, "P-101", store, session=session, require_confirmation=True,
        nlu=engine if live_frame else local, dtmf_digit=key,
    )
    print("RxVoice   ", decision.response_text)
    return decision.action


def replay(index):
    text, _, _, content = json.loads(Path(f"live/{index}F.json").read_text())
    data = {"choices": [{"message": {"content": content}}]}
    response = Mock(status_code=200, content=json.dumps(data).encode(), headers={})
    response.json.return_value = data
    client.post.return_value = response
    return turn(text, live_frame=True)


try:
    for index, title in [(3, "Noisy eligibility question"), (8, "Two products"),
                         (11, "Corrected dose"), (16, "Two prescription numbers")]:
        session = CallSession(authenticated=True, bound_patient_id="P-101")
        print("\n---", title, "---")
        action = replay(index)
        if action == "clarify_product":
            if index == 8:
                action = turn("Eliquis five milligrams")
            else:
                action = turn("", "4092")
        if action == "confirm_refill":
            turn("cancel", "1")
        assert session.active_offer is None
        assert _IsolatedStoreMixin()._get_refills(store, "RX-4092") == 2
    session = CallSession(authenticated=True, bound_patient_id="P-101")
    print("\n--- Confirm in a temporary database ---")
    action = replay(14)
    assert action == "confirm_refill"
    action = turn("", "1")
    assert action == "refill_confirmed", action
    assert _IsolatedStoreMixin()._get_refills(store, "RX-4092") == 1
    turn("", "1")
    assert _IsolatedStoreMixin()._get_refills(store, "RX-4092") == 1
    print("One refill recorded. Repeated key did not duplicate it.")
finally:
    time.sleep(.4)
    tmp.cleanup()
