"""Offline speech capture. Keep the recording and transcript out of logs."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).parent.resolve()
sys.path.insert(0,str(ROOT/"local_asr"))
import vosk
vosk.SetLogLevel(-1)
model=vosk.Model(str(ROOT/"local_asr/vosk-model-small-en-us-0.15"))

def recognize(samples,digits=False):
    args=[model,16000]
    if digits:
        args.append(json.dumps(["zero one two three four five six seven eight nine oh","[unk]"]))
    rec=vosk.KaldiRecognizer(*args)
    parts=[]
    for pos in range(0,len(samples),4000):
        if rec.AcceptWaveform(samples[pos:pos+4000]):
            parts.append(json.loads(rec.Result())["text"])
    parts.append(json.loads(rec.FinalResult())["text"])
    return " ".join(filter(None,parts))

if __name__=="__main__":
    import wave,audioop
    rows=[]
    for path in sorted((ROOT/"speakers").glob("*.wav")):
        if "_" in path.name:continue
        with wave.open(str(path)) as w:
            samples=audioop.ratecv(w.readframes(w.getnframes()),2,1,24000,16000,None)[0]
        start=time.perf_counter()
        rows.append([path.stem,recognize(samples),recognize(samples,True),round((time.perf_counter()-start)*1000)])
        print(rows[-1])
    Path("local-digits.json").write_text(json.dumps(rows,indent=2))
