import unittest, time
from trial import Trial, number_reply
from concurrent.futures import ThreadPoolExecutor

class LocalPilot(unittest.TestCase):
    def test_speaker_numbers(self):
        for reply in ("4, 0, 9, 2.", "four zero nine two", "4092"):
            self.assertEqual(number_reply(reply), "4092")
        for reply in ("for 092", "09.2", "1", "nine unknown two zero", "4 mg"):
            self.assertFalse(number_reply(reply))

    def test_five_sessions(self):
        def run(i):
            c=Trial()
            try:
                d=c.turn("refill")
                self.assertEqual(d.action,"confirm_refill")
                ticket=c.ticket
                c.finish(ticket,i!=0)
                self.assertFalse(c.finish(ticket,True))
                result=c.turn("confirm" if i!=1 else "cancel")
                self.assertEqual(result.action,["clarify_intent","cancelled","refill_confirmed","refill_confirmed","refill_confirmed"][i])
                c.finish(c.ticket,False)
                if i>1:
                    replay=c.turn("receipt")
                    self.assertEqual(replay.action,"receipt_replay")
                    self.assertEqual(replay.response_text,result.response_text)
                    c.finish(c.ticket,True)
                status=c.turn("status")
                self.assertIn("2 refills" if i<2 else "1 refill",status.response_text)
                return c.session.call_id
            finally:
                time.sleep(.4)
                c.tmp.cleanup()
        with ThreadPoolExecutor(5) as pool:
            self.assertEqual(len(set(pool.map(run,range(5)))),5)


    def test_response_lost_after_commit(self):
        c=Trial()
        try:
            c.turn("refill")
            c.finish(c.ticket,True)
            ticket=c.ticket
            done=c.turn("confirm")
            self.assertFalse(c.accepts(ticket,"confirm"))
            self.assertTrue(c.accepts(ticket,"receipt"))
            self.assertEqual(c.turn("receipt").response_text,done.response_text)
            c.finish(c.ticket,True)
            self.assertFalse(c.accepts(ticket,"receipt"))
            self.assertIn("1 refill remaining",c.turn("status").response_text)
        finally:
            time.sleep(.4)
            c.tmp.cleanup()
