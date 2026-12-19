"""Free Spoken Digit Dataset (CC BY-SA 4.0), https://github.com/Jakobovski/free-spoken-digit-dataset
Combine 4 isolated digits per speaker with 170 ms pauses. Local testing only.
"""
import io, wave, requests, concurrent.futures, audioop
from pathlib import Path
root = Path('speakers')
root.mkdir(exist_ok=True)
def collect(speaker):
    chunks=[]
    for digit in "4092":
        name = f"{digit}_{speaker}_0.wav"
        path=root/name
        if not path.exists():
            r=requests.get("https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/"+name,timeout=15)
            r.raise_for_status()
            path.write_bytes(r.content)
        with wave.open(str(path)) as w:
            assert w.getparams()[:3]==(1,2,8000)
            chunks.append(w.readframes(w.getnframes()))
    raw=bytes(3200)+bytes(2720).join(chunks)+bytes(6400)
    with wave.open(str(root/(speaker+'.wav')),'wb') as w:
        w.setparams((1,2,24000,0,'NONE','NONE'))
        w.writeframes(audioop.ratecv(raw,2,1,8000,24000,None)[0])
    print(speaker)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    for f in [pool.submit(collect,s) for s in ['jackson','nicolas','theo','yweweler','george','lucas']]:
        try:f.result()
        except Exception as e: print(type(e).__name__,str(e)[:140])
