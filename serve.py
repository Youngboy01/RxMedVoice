"""Loopback-only synthetic trial. Speech stays in local memory."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from trial import Trial, ROOT, CLIPS, key_for, MENU
from listen import recognize
from trial import number_reply
import hashlib,json,base64,secrets,sys,time
from collections import OrderedDict
calls=OrderedDict()
assets={}
for line in (CLIPS/"timings.jsonl").read_text().splitlines():
    row=json.loads(line)
    if row.get("status")=="verified" and "digest" in row:
        wav=(CLIPS/(row["key"]+".wav")).read_bytes()
        if hashlib.sha256(wav).hexdigest()==row["digest"]:
            assets[row["key"]]=base64.b64encode(wav).decode()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,data,mime="application/json",code=200):
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.headers.get("Host")!=host:return self.send_error(403)
        if self.path=="/":return self.send((ROOT/"trial.html").read_bytes(),"text/html; charset=utf-8")
        if self.path=="/speaker.wav":return self.send((ROOT/"speakers"/"lucas.wav").read_bytes(),"audio/wav")
        self.send_error(404)
    def do_POST(self):
        if self.headers.get("Origin")!="http://"+host or self.headers.get("Host")!=host or self.path not in ("/turn","/digits","/speech"):
            return self.send_error(403)
        try:
            size=int(self.headers.get("Content-Length","0"))
            if self.path in ("/digits","/speech"):
                if not 0<size<=256000 or size%2:raise ValueError()
                text=recognize(self.rfile.read(size), self.path=="/digits")
                digits=number_reply(text) if self.path=="/digits" else text
                return self.send(json.dumps(dict(digits=digits)).encode())
            if not 0<size<1024:raise ValueError()
            q=json.loads(self.rfile.read(size))
            op=q["op"]
            if op=="start":
                call=Trial()
                calls[call.session.call_id]=call
                if len(calls)>5:calls.popitem(last=False)
                return self.send(json.dumps(dict(id=call.session.call_id,ticket=call.ticket)).encode())
            call=calls[q["id"]]
            if not call.accepts(q["ticket"],op):raise ValueError()
            if op in ("heard","cut"):
                if call.playing is None:raise ValueError()
                call.finish(call.ticket,op=="heard")
                call.ticket=secrets.token_hex(12)
                return self.send(json.dumps(dict(ticket=call.ticket)).encode())
            if op=="spoken":
                value=q["text"].strip()
                if not value or len(value)>220:raise ValueError()
                d=call.turn(op,spoken=value)
            else:
                if op not in MENU and op!="receipt" and not number_reply(op):raise ValueError()
                d=call.turn(op)
            data=dict(ticket=call.ticket,text=d.response_text,action=d.action,audio=assets.get(key_for(d)))
            self.send(json.dumps(data).encode())
        except (KeyError,TypeError,ValueError):
            self.send(b'{"error":"No active response. Start a new trial."}',code=409)
if __name__=="__main__":
    server=HTTPServer(("127.0.0.1",int(sys.argv[1]) if len(sys.argv)>1 else 8787),Handler)
    host="127.0.0.1:"+str(server.server_port)
    print("http://"+host,flush=True)
    server.serve_forever()
