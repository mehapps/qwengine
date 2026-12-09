"""CPU, no model: server.Outbox delivery with the decode-step hold (wakes wait for Decoder.on_launch's flush or
release), order kept, a closed loop never raising out of flush.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_outbox.py"""
import asyncio
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import server  # noqa: E402

Outbox = server.Outbox


def test_hold_flush_release():
    loop = asyncio.new_event_loop()
    th = threading.Thread(target=loop.run_forever, daemon=True)
    th.start()
    q, box = asyncio.Queue(), Outbox(loop)

    async def drain():
        await asyncio.sleep(0.05)  # (pending call_soon_threadsafe callbacks run first)
        return [q.get_nowait() for _ in range(q.qsize())]

    def got():  # items delivered to q so far (read on the loop)
        return asyncio.run_coroutine_threadsafe(drain(), loop).result()
    try:
        box.put(q, 1)  # no hold: delivered at once
        assert got() == [1]
        Outbox.hold = True
        box.put(q, 2)
        box.put(q, 3)
        assert got() == [] and box in Outbox.pending
        Outbox.flush()  # (the Decoder, after its launch)
        assert got() == [2, 3] and not Outbox.pending and Outbox.hold
        box.put(q, 4)
        Outbox.release()  # (prefill / admission / idle)
        assert got() == [4] and not Outbox.hold
        dead = Outbox(asyncio.new_event_loop())
        dead.loop.close()
        Outbox.hold = True
        dead.put(q, 5)
        box.put(q, 6)
        Outbox.flush()  # the closed loop is skipped, never raises
        assert got() == [6] and not Outbox.pending
    finally:
        Outbox.release()
        loop.call_soon_threadsafe(loop.stop)
        th.join()


def test_scheduler_delivers_everything():
    """Scheduler + a fake engine with a Decoder (on_launch called mid-step, as Decoder._launch does): every request's
    deltas arrive complete and in order, then its end (a decode, a prefill interleaved, the idle release)."""
    from test_batch_sched import FakeEngine

    class Dec:
        on_launch = None

    class Eng(FakeEngine):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.dec, self.held = Dec(), 0

        def decode_step(self, reqs):
            self.held += bool(Outbox.pending)  # the previous step's wakes wait for this launch
            self.dec.on_launch()
            super().decode_step(reqs)

    loop = asyncio.new_event_loop()
    th = threading.Thread(target=loop.run_forever, daemon=True)
    th.start()
    eng = Eng(slots=4, chunk_s=0.01, step_s=0.005)
    sched, box = server.Scheduler(eng), Outbox.of(loop)
    assert eng.dec.on_launch == Outbox.flush

    async def one(spec, delay):
        await asyncio.sleep(delay)
        q, out = asyncio.Queue(), []
        sched.submit(eng.request([{'content': spec}], emit=lambda *m: box.put(q, m)))
        while True:
            kind, val = await asyncio.wait_for(q.get(), 30)
            if kind != 'delta':
                return kind, ''.join(out)
            out.append(val[1])

    async def main():
        return await asyncio.gather(one('a:2:40', 0), one('b:3:25', 0.05))
    try:
        res = asyncio.run_coroutine_threadsafe(main(), loop).result(60)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        th.join()
    assert res == [('done', ''.join(f'a{i} ' for i in range(40))), ('done', ''.join(f'b{i} ' for i in range(25)))], res
    assert eng.held > 10 and not Outbox.pending, eng.held


if __name__ == '__main__':
    test_hold_flush_release()
    test_scheduler_delivers_everything()
    print('ALL OK')
