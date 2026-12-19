# RxVoice local trial

Use fictional data only. Run from the repository root in PowerShell with uv installed. Setup creates a Python 3.11 environment and downloads the Vosk English model with a checksum check.

    .\setup-pilot.ps1
    .\.venv\Scripts\python.exe -B serve.py

Open http://127.0.0.1:8787 in Chrome. Stop the server with Ctrl+C. Use headphones. Start each participant with New trial. Opening a sixth session displaces the oldest. The loopback server handles requests serially and has no production identity layer. Do not bind it to the network.

The local trial uses a new temporary SQLite store per participant, the local extractor and verified synthetic Gradium recordings. It never calls Gemini or Gradium. Speak captures up to seven seconds and posts audio to the local recognizer in memory. Check the words before sending. Speak Rx number uses a restricted digit vocabulary. Wrong numbers are possible. Check against the fictional label. The optional interruption microphone measures sound energy only and can trigger on noise. Turn it off after testing. Matched verified clips play automatically. Other replies are text only, and an unheard offer cannot be redeemed. Date-dependent responses may lose clip coverage as the fixture date changes. An audio error after a successful transaction never means the refill should be resubmitted.

## Five participant protocol

Use fictional RX4092 and RX4093 only. Each participant should perform all items in a new trial, in a different order where possible. Reset before each refill exercise. Do not collect real patient details or save microphone audio.

1. Ask about early pickup, then use Speak Rx number and say four zero nine two. Correct errors before sending. Confirm that a subsequent 1 cannot submit a refill.
2. Request apixaban. Interrupt during the readback using your own voice. Press 1. No refill should occur.
3. Request apixaban again. Listen through the complete offer. Confirm once, interrupt during the receipt, then replay it. Check status for exactly one refill remaining.
4. Choose atorvastatin and cancel. Test a delayed or repeated confirmation. It must have no effect.
5. Try an unprompted question or self-correction with the Speak control. Record whether the transcript required editing and whether the answer was useful.

Record anonymous participant number, task, success, time to playback, unnecessary clarification, false interruption, wrong number, and notes. Stop on any duplicate, unintended submission, incorrect medication, cross-session disclosure or inaccessible receipt. Review drug pronunciation by ear. Automated verification accepted split words such as “a Pixaban”. This is not a substitute for pharmacist review.

## Offline verification

    .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe -B measure.py
    .\.venv\Scripts\python.exe -B replay_dialogue.py
    .\.venv\Scripts\python.exe -B disconnect_check.py

The replay uses saved synthetic Gemini replies. The disconnect check deliberately discards a successful HTTP response, rejects duplicate confirmation and retrieves the receipt. Recovery is limited to the same authenticated session for 180 seconds and does not survive a process restart.

## Evidence and limits

The pilot passed 194 tests and 36 offline cases. Five simulated sessions tested database isolation. A live five-person study remains outstanding. See [speaker attribution](AUDIO_SOURCES.md).

- brief-comparison.json compares 29 historical Gemini inputs against the shorter prompt. Total tokens fell from 8,247 to 6,135. First actions and offer presence matched. One follow-up required more clarification.
- clips/timings.jsonl records 11 synthetic Gradium readbacks. Median first PCM was 883 ms after voice lookup. Median time to verified output was 12.44 seconds. Local browser playback uses preverified recordings and does not measure live generation.
- The HTTP server handles requests serially. This demonstration is unsuitable for real patient data or dispensing.
