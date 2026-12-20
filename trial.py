"""Local synthetic pharmacy. No cloud inputs and no real patient database."""
from pathlib import Path
import hashlib, json, secrets, shutil, tempfile, time
from rxvoice.build_data import init_sqlite_db
from rxvoice.memory_store import PharmacyMemoryStore
from rxvoice.safety_gate import CallSession, process_caller_request, record_delivery, recover_receipt
from rxvoice.gradium_bridge import PlaybackGate
from rxvoice.nlu_extractor import DeterministicNLUExtractor, _SPOKEN_DIGITS

def number_reply(text):
    parts = text.lower().rstrip(".").replace(",", " ").split()
    value = "".join(_SPOKEN_DIGITS.get(part, part) for part in parts)
    if value.isascii() and value.isdigit() and 4 <= len(value) <= 12:
        return value
    return ""


ROOT=Path(__file__).resolve().parent
MENU={"refill":"Refill Eliquis 5 mg RX4092","status":"Check the status of RX4092",
      "timing":"Can I pick up my medication early?", "number":"4092",
      "confirm":"1","cancel":"2","second":"Refill atorvastatin 20 mg RX4093"}
CLIPS=ROOT/"clips"

def key_for(d):
    return hashlib.sha256(json.dumps([d.response_text,d.critical_tokens]).encode()).hexdigest()

class Trial:
    def __init__(self):
        self.tmp=tempfile.TemporaryDirectory()
        base=Path(self.tmp.name)
        shutil.copyfile(ROOT/"data/pharmacy_kg.json",base/"pharmacy_kg.json")
        init_sqlite_db(base/"pharmacy.db")
        self.store=PharmacyMemoryStore(data_dir=base)
        self.store.preload()
        self.nlu=DeterministicNLUExtractor(kg=self.store.kg)
        self.session=CallSession(authenticated=True,bound_patient_id="P-101")
        self.gate=PlaybackGate(self.session.call_id,self.session.incarnation_id)
        self.playing=None
        self.receipt_ticket=None
        self.ticket=secrets.token_hex(12)

    def finish(self,ticket,complete):
        if not self.playing or ticket!=self.ticket:
            return False
        d,epoch=self.playing
        self.playing=None
        if complete:
            complete=self.gate.mark_completed(self.session.call_id,self.session.incarnation_id,epoch)
        else:
            self.gate.interrupt()
        record_delivery(self.session,d,complete)
        if complete and d.receipt_id:
            self.receipt_ticket=None
        return complete

    def accepts(self, ticket, choice):
        return bool(ticket) and (ticket==self.ticket or
            (choice=="receipt" and ticket==self.receipt_ticket))

    def turn(self,choice,spoken=None):
        if self.playing:
            self.finish(self.ticket,False)
        if choice=="receipt":
            d=recover_receipt(self.session,"P-101",self.store)
            if d is None:
                raise ValueError("No unplayed receipt in this call")
        else:
            t = spoken if spoken is not None else (MENU[choice] if choice in MENU else number_reply(choice))
            if not t:
                raise ValueError("Invalid choice")
            keyed = spoken is None and t.isdigit()
            _,d=process_caller_request("" if keyed else t,"P-101",self.store,
                session=self.session,nlu=self.nlu,require_confirmation=True,
                dtmf_digit=t if keyed else None,playback_gate=self.gate)
        self.receipt_ticket=self.ticket if d.receipt_id else None
        self.playing=d,self.gate.generation
        self.ticket=secrets.token_hex(12)
        return d

def samples():
    for sequence in (("refill","confirm","status","timing","number"),("second","cancel"),("timing","number"),("confirm",),("status","second","confirm"),("refill","cancel")):
        call=Trial()
        for choice in sequence:
            d=call.turn(choice)
            yield d
            call.finish(call.ticket,True)

if __name__=="__main__":
    for d in samples():print(d.action,d.response_text,d.critical_tokens)
