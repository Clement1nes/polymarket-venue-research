"""How late do the exchanges' Bitcoin trade feeds arrive on this machine, and how far away is Polymarket?
python scripts/feed_delay.py [seconds a feed]        (free, no key, nothing is traded; needs only requests and websocket-client)

Every exchange stamps a trade with its own clock. This listens to each BTC trade stream in turn and takes arrival
time minus that stamp, with this machine's clock corrected against an NTP server first: a delay of tens of
milliseconds means nothing on a clock that is tens of milliseconds off. Then it times a small request to
Polymarket's order API on an open connection (the trip to its front door, which may be a CDN edge and not the
matching engine).
"""
import json
import socket
import struct
import sys
import time
from datetime import datetime

import requests
import websocket

iso_ms = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000      # noqa: E731
# name: (addresses to try, subscription to send, message -> the exchange's time stamps in ms)
FEEDS = {
    "binance": (("wss://stream.binance.com:9443/ws/btcusdt@trade", "wss://data-stream.binance.vision/ws/btcusdt@trade"), None,
                lambda m: [m["T"]] if "T" in m else []),
    "coinbase": (("wss://ws-feed.exchange.coinbase.com",), {"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["matches"]},
                 lambda m: [iso_ms(m["time"])] if m.get("type") == "match" else []),
    "kraken": (("wss://ws.kraken.com/v2",), {"method": "subscribe", "params": {"channel": "trade", "symbol": ["BTC/USD"], "snapshot": False}},
               lambda m: [iso_ms(t["timestamp"]) for t in m.get("data", [])] if m.get("channel") == "trade" else []),
    "bitstamp": (("wss://ws.bitstamp.net",), {"event": "bts:subscribe", "data": {"channel": "live_trades_btcusd"}},
                 lambda m: [int(m["data"]["microtimestamp"]) / 1000] if m.get("event") == "trade" else []),
}
POLYMARKET, NTP = "https://clob.polymarket.com/time", "pool.ntp.org"


def precise_clock():
    """A wall clock with the resolution of the performance counter: Windows' time.time() ticks every 15.6 ms before
    Python 3.13, so it is read once, at the instant it ticks, and the counter carries on from there."""
    t = time.time()
    while (wall := time.time()) == t:
        pass
    base = time.perf_counter()
    return lambda: wall + time.perf_counter() - base


def sntp(packet: bytes, sent: float, received: float) -> tuple:
    """(this clock minus the server's, round trip) in seconds from one SNTP reply."""
    at = lambda i: (lambda sec, frac: sec - 2208988800 + frac / 2**32)(*struct.unpack("!II", packet[i:i + 8]))      # noqa: E731
    got, replied = at(32), at(40)
    return ((sent - got) + (received - replied)) / 2, (received - sent) - (replied - got)


def clock_offset(now, tries: int = 8) -> tuple:
    """The exchange with the shortest round trip is the most exact: its error is at most half that round trip."""
    best = None
    for _ in range(tries):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(3)
            t1 = now()
            s.sendto(b"\x1b" + 39 * b"\0" + struct.pack("!II", int(t1) + 2208988800, int((t1 % 1) * 2**32)), (NTP, 123))
            data, _ = s.recvfrom(48)
            off, rt = sntp(data, t1, now())
            s.close()
            if best is None or rt < best[1]:
                best = (off, rt)
        except OSError:
            pass
        time.sleep(0.2)
    if best is None:
        raise SystemExit("no answer from the NTP server: without a clock check the delays mean nothing")
    return best


def pct(xs: list, q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def connect(urls, hello):
    """A stream is dropped now and then: try each address a few times."""
    for attempt in range(8):
        try:
            ws = websocket.create_connection(urls[attempt % len(urls)], timeout=15)
            if hello:
                ws.send(json.dumps(hello))
            return ws
        except (websocket.WebSocketException, OSError):
            time.sleep(1)
    return None


def listen(name: str, seconds: float, now, off: float) -> dict:
    urls, hello, stamps = FEEDS[name]
    ws, end, late, drops = connect(urls, hello), now() + seconds, [], 0
    while ws is not None and now() < end:
        try:
            m = json.loads(ws.recv())
        except websocket.WebSocketTimeoutException:              # a quiet feed: nothing traded for 15 s
            continue
        except (websocket.WebSocketException, OSError, ValueError):
            ws, drops = connect(urls, hello), drops + 1
            continue
        at = (now() - off) * 1000
        late += [at - t for t in (stamps(m) if isinstance(m, dict) else [])]
    if ws is not None:
        ws.close()
    if not late:
        return {"trades": 0, "drops": drops}
    return {"trades": len(late), "drops": drops, "min": round(min(late), 1), **{k: round(pct(late, q), 1) for k, q in (("p10", .1), ("median", .5), ("p90", .9))}}


def main(seconds: float):
    now = precise_clock()
    off, rt = clock_offset(now)
    out = {"host": socket.gethostname(), "at": int(time.time()), "clock_minus_ntp_ms": round(off * 1000, 1), "ntp_round_trip_ms": round(rt * 1000, 1), "delay_ms": {}}
    for name in FEEDS:
        out["delay_ms"][name] = listen(name, seconds, now, off)
    out["clock_minus_ntp_after_ms"] = round(clock_offset(now)[0] * 1000, 1)
    s = requests.Session()
    s.get(POLYMARKET, timeout=10)                               # opens the connection; the timed requests reuse it
    trip = []
    for _ in range(20):
        t = time.perf_counter()
        s.get(POLYMARKET, timeout=10)
        trip.append((time.perf_counter() - t) * 1000)
    out["polymarket_round_trip_ms"] = {"min": round(min(trip), 1), "median": round(pct(trip, .5), 1), "p90": round(pct(trip, .9), 1)}
    print(json.dumps(out))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 60)
