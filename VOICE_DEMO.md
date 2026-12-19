# RxVoice synthetic demo

Run from the repository root after installing dependencies with uv.

    uv run python demo.py
    uv run python -m unittest discover -s tests -v
    uv run python measure.py

The demo replays five saved Gemini responses from live/ and processes follow-ups locally in synthetic authenticated sessions. It writes only to a temporary test store. The final conversation checks that a repeated keypad confirmation records one refill. No microphone or API credentials are needed. The optional live mode in measure.py requires private research tooling and is outside this demo.
