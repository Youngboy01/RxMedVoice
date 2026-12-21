# RxVoice

RxVoice is a pharmacy voice assistant prototype that lets callers check prescription details and request refills. It simulates routine refills and routes requests that need pharmacist review to a separate queue.

## What sets it apart

- **Medication recognition.** A pharmacy knowledge graph connects brand and generic names and flags similar-sounding medications for clarification.
- **Verified readback.** RxVoice transcribes its own generated speech and checks the medication, strength, and prescription number against the intended response before playback.
- **Confirmation tied to delivery.** A caller must receive the refill offer and explicitly confirm it. An interruption or emergency cancels the pending offer.

RxVoice uses fictional patient records and does not dispense medication.
