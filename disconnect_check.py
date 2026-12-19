"""Discard a real localhost response after submission and recover with previous ticket."""
import threading,requests,time
import serve
from http.server import HTTPServer
server=HTTPServer(("127.0.0.1",0),serve.Handler)
serve.host="127.0.0.1:"+str(server.server_port)
origin="http://"+serve.host
threading.Thread(target=server.serve_forever,daemon=True).start()
def send(op,session=None):
    return requests.post(origin+"/turn",headers={"Origin":origin},json={"op":op,**(session or {})},timeout=8)
try:
    s=send("start").json()
    reply=send("refill",s).json()
    assert reply["audio"] and reply["action"]=="confirm_refill"
    s["ticket"]=reply["ticket"]
    s.update(send("heard",s).json())
    assert send("confirm",s).status_code==200
    assert send("confirm",s).status_code==409
    replay=send("receipt",s).json()
    assert replay["action"]=="receipt_replay" and replay["audio"]
    s["ticket"]=replay["ticket"]
    s.update(send("heard",s).json())
    result=send("status",s).json()
    assert "1 refill remaining" in result["text"]
    print("Discarded commit response. Duplicate rejected. Receipt replayed. One refill remaining.")
finally:
    server.shutdown()
    server.server_close()
    time.sleep(.4)
    for call in serve.calls.values():call.tmp.cleanup()
