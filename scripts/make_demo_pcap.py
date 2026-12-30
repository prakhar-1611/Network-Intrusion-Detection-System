"""Generate samples/demo_traffic.pcap, a small synthetic capture for demos.

It contains ordinary web/DNS traffic plus three attack patterns: a SYN port
scan, an HTTP request flood, and an SSH password-guessing loop. Every packet
is crafted with scapy and written to a file; nothing is sent on a network.

The traffic is synthetic, so the model's verdicts on it show how the pipeline
works end to end, not how accurate the model is. Accuracy numbers come from
the CIC-IDS-2017 test split (see README).

    python scripts/make_demo_pcap.py --out samples/demo_traffic.pcap
"""
import argparse
import os
import random

from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.dns import DNS, DNSQR
from scapy.packet import Raw
from scapy.utils import wrpcap

CLIENT_NET = "192.168.10."
SERVER = "192.168.10.50"
ATTACKER = "172.16.0.1"


class Clock:
    def __init__(self, start=1_700_000_000.0):
        self.t = start

    def tick(self, dt):
        self.t += dt
        return self.t


def tcp_session(clock, rng, src, dst, sport, dport, requests, req_size,
                resp_size, think=0.02):
    """A full TCP conversation: handshake, request/response pairs, FIN close."""
    pkts = []
    seq, ack = rng.randint(1000, 10**6), rng.randint(1000, 10**6)

    def add(pkt, dt):
        pkt.time = clock.tick(dt)
        pkts.append(pkt)

    c2s = IP(src=src, dst=dst)
    s2c = IP(src=dst, dst=src)
    add(c2s / TCP(sport=sport, dport=dport, flags="S", seq=seq, window=64240), 0.001)
    add(s2c / TCP(sport=dport, dport=sport, flags="SA", seq=ack, ack=seq + 1, window=65160), 0.0005)
    add(c2s / TCP(sport=sport, dport=dport, flags="A", seq=seq + 1, ack=ack + 1, window=502), 0.0003)
    seq, ack = seq + 1, ack + 1
    for _ in range(requests):
        add(c2s / TCP(sport=sport, dport=dport, flags="PA", seq=seq, ack=ack, window=502)
            / Raw(b"x" * req_size), think)
        seq += req_size
        add(s2c / TCP(sport=dport, dport=sport, flags="PA", seq=ack, ack=seq, window=509)
            / Raw(b"y" * resp_size), rng.uniform(0.002, 0.03))
        ack += resp_size
    add(c2s / TCP(sport=sport, dport=dport, flags="FA", seq=seq, ack=ack, window=502), 0.001)
    add(s2c / TCP(sport=dport, dport=sport, flags="FA", seq=ack, ack=seq + 1, window=509), 0.0005)
    add(c2s / TCP(sport=sport, dport=dport, flags="A", seq=seq + 1, ack=ack + 1, window=502), 0.0003)
    return pkts


def benign_traffic(clock, rng, n_sessions=40):
    pkts = []
    for _ in range(n_sessions):
        client = CLIENT_NET + str(rng.randint(100, 200))
        if rng.random() < 0.3:
            # dns lookup
            sport = rng.randint(40000, 60000)
            q = IP(src=client, dst="192.168.10.3") / UDP(sport=sport, dport=53) / DNS(
                rd=1, qd=DNSQR(qname=f"site{rng.randint(1, 50)}.example.com"))
            q.time = clock.tick(rng.uniform(0.05, 0.4))
            r = IP(src="192.168.10.3", dst=client) / UDP(sport=53, dport=sport) / Raw(b"r" * 90)
            r.time = clock.tick(0.004)
            pkts += [q, r]
        else:
            clock.tick(rng.uniform(0.05, 0.6))
            pkts += tcp_session(clock, rng, client, f"93.184.{rng.randint(1, 250)}.{rng.randint(1, 250)}",
                                rng.randint(40000, 60000), 443,
                                requests=rng.randint(2, 8), req_size=rng.randint(200, 600),
                                resp_size=rng.randint(1000, 1460), think=rng.uniform(0.05, 0.3))
    return pkts


def port_scan(clock, rng, n_ports=300):
    pkts = []
    sport = 54321
    for dport in rng.sample(range(1, 10000), n_ports):
        syn = IP(src=ATTACKER, dst=SERVER) / TCP(sport=sport, dport=dport, flags="S", window=1024)
        syn.time = clock.tick(0.002)
        rst = IP(src=SERVER, dst=ATTACKER) / TCP(sport=dport, dport=sport, flags="RA", window=0)
        rst.time = clock.tick(0.0002)
        pkts += [syn, rst]
    return pkts


def http_flood(clock, rng, n_conns=150):
    pkts = []
    for _ in range(n_conns):
        pkts += tcp_session(clock, rng, ATTACKER, SERVER, rng.randint(30000, 65000), 80,
                            requests=1, req_size=rng.randint(300, 420), resp_size=rng.randint(300, 900),
                            think=0.001)
    return pkts


def ssh_bruteforce(clock, rng, n_attempts=60):
    pkts = []
    for _ in range(n_attempts):
        pkts += tcp_session(clock, rng, ATTACKER, SERVER, rng.randint(30000, 65000), 22,
                            requests=rng.randint(4, 6), req_size=rng.randint(40, 120),
                            resp_size=rng.randint(40, 200), think=0.05)
        clock.tick(0.3)
    return pkts


def build(seed=7):
    rng = random.Random(seed)
    clock = Clock()
    pkts = []
    pkts += benign_traffic(clock, rng, 40)
    pkts += port_scan(clock, rng)
    pkts += benign_traffic(clock, rng, 30)
    pkts += http_flood(clock, rng)
    pkts += benign_traffic(clock, rng, 30)
    pkts += ssh_bruteforce(clock, rng)
    pkts += benign_traffic(clock, rng, 20)
    return pkts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="samples/demo_traffic.pcap")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    packets = build(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    wrpcap(args.out, packets)
    print(f"Wrote {len(packets):,} packets to {args.out}")
