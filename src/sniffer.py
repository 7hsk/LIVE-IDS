"""
sniffer.py
==========
Scapy-based packet sniffer that runs in a background thread.
Extracts basic features from live packets and maps them to the
NSL-KDD 42-feature format for DL model inference.
"""

import time
import logging
import threading
import numpy as np
import pandas as pd
from collections import deque

logging.basicConfig(level=logging.INFO, format="[SNIFFER] %(message)s")
log = logging.getLogger(__name__)

# ── NSL-KDD feature names (41 features, label excluded) ─────────────────────
NSL_KDD_FEATURES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

# ── Common port → service mapping (simplified) ──────────────────────────────
PORT_SERVICE_MAP = {
    80: "http", 443: "http", 8080: "http",
    21: "ftp", 20: "ftp_data",
    22: "ssh", 23: "telnet", 25: "smtp",
    53: "domain_u", 110: "pop_3", 143: "imap4",
    139: "netbios_ssn", 445: "netbios_ssn",
    161: "snmp", 389: "ldap", 993: "imap4",
    995: "pop_3", 3306: "sql_net", 5432: "sql_net",
    6667: "IRC", 513: "login", 514: "shell",
}


def _map_protocol(proto_num):
    """Map IP protocol number to NSL-KDD protocol type string."""
    mapping = {6: "tcp", 17: "udp", 1: "icmp"}
    return mapping.get(proto_num, "tcp")


def _map_service(port):
    """Map destination port to an NSL-KDD service name."""
    return PORT_SERVICE_MAP.get(port, "other")


def _map_tcp_flags(flags_int):
    """Map TCP flags to NSL-KDD flag field."""
    if flags_int is None:
        return "SF"
    # Common TCP flag combinations — default to SF (normal established)
    # since most real traffic is from established connections
    flag_map = {
        0x02: "S0",     # SYN only
        0x12: "S1",     # SYN+ACK
        0x10: "SF",     # ACK (established)
        0x18: "SF",     # ACK+PSH (data transfer)
        0x19: "SF",     # ACK+PSH+FIN
        0x11: "SF",     # ACK+FIN
        0x04: "REJ",    # RST
        0x14: "RSTR",   # RST+ACK
        0x01: "SF",     # FIN
        0x00: "SF",     # No flags
    }
    # Default to SF for unknown combos — most are normal traffic variants
    return flag_map.get(flags_int, "SF")


class ConnectionTracker:
    """
    Tracks recent connections in a sliding window to compute
    traffic-based features (count, srv_count, error_rates, etc.).
    """

    def __init__(self, window_seconds=2.0):
        self.window = window_seconds
        self.recent_connections = deque(maxlen=1000)

    def add(self, timestamp, src_ip, dst_ip, dst_port, service, flag, protocol):
        self.recent_connections.append({
            "time": timestamp,
            "src": src_ip,
            "dst": dst_ip,
            "port": dst_port,
            "service": service,
            "flag": flag,
            "protocol": protocol,
        })

    def get_stats(self, current_time, dst_ip, dst_port, service):
        """Compute window-based features for the current connection."""
        cutoff = current_time - self.window
        recent = [c for c in self.recent_connections if c["time"] >= cutoff]

        if not recent:
            return {
                "count": 1, "srv_count": 1,
                "serror_rate": 0.0, "srv_serror_rate": 0.0,
                "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
                "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
                "srv_diff_host_rate": 0.0,
                "dst_host_count": 1, "dst_host_srv_count": 1,
                "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0.0,
                "dst_host_same_src_port_rate": 1.0,
                "dst_host_srv_diff_host_rate": 0.0,
                "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0,
                "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0,
            }

        count = len(recent)
        same_srv = sum(1 for c in recent if c["service"] == service)
        srv_count = same_srv
        same_dst = [c for c in recent if c["dst"] == dst_ip]
        dst_host_count = len(same_dst)
        dst_host_srv_count = sum(1 for c in same_dst if c["service"] == service)

        # Error rates
        s_errors = sum(1 for c in recent if c["flag"] in ("S0", "S1", "S2", "S3"))
        r_errors = sum(1 for c in recent if c["flag"] in ("REJ", "RSTR", "RSTOS0"))

        serror_rate = s_errors / count if count > 0 else 0.0
        rerror_rate = r_errors / count if count > 0 else 0.0
        same_srv_rate = same_srv / count if count > 0 else 0.0
        diff_srv_rate = 1.0 - same_srv_rate

        return {
            "count": count,
            "srv_count": srv_count,
            "serror_rate": serror_rate,
            "srv_serror_rate": serror_rate,
            "rerror_rate": rerror_rate,
            "srv_rerror_rate": rerror_rate,
            "same_srv_rate": same_srv_rate,
            "diff_srv_rate": diff_srv_rate,
            "srv_diff_host_rate": 0.0,
            "dst_host_count": max(dst_host_count, 1),
            "dst_host_srv_count": max(dst_host_srv_count, 1),
            "dst_host_same_srv_rate": dst_host_srv_count / max(dst_host_count, 1),
            "dst_host_diff_srv_rate": 1.0 - (dst_host_srv_count / max(dst_host_count, 1)),
            "dst_host_same_src_port_rate": 0.5,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": serror_rate,
            "dst_host_srv_serror_rate": serror_rate,
            "dst_host_rerror_rate": rerror_rate,
            "dst_host_srv_rerror_rate": rerror_rate,
        }


def extract_features(packet, tracker: ConnectionTracker) -> dict | None:
    """
    Extract NSL-KDD-style features from a Scapy packet.
    Returns a dict with all 41 feature values, or None if packet is not IP.
    """
    try:
        from scapy.all import IP, TCP, UDP, ICMP
    except ImportError:
        return None

    if not packet.haslayer(IP):
        return None

    ip = packet[IP]
    now = time.time()

    # ── Basic features ────────────────────────────────────────────────────
    protocol = _map_protocol(ip.proto)
    src_ip = ip.src
    dst_ip = ip.dst
    src_bytes = len(packet)
    dst_bytes = 0

    dst_port = 0
    tcp_flags = None

    if packet.haslayer(TCP):
        tcp = packet[TCP]
        dst_port = tcp.dport
        tcp_flags = int(tcp.flags)
        dst_bytes = len(bytes(tcp.payload)) if tcp.payload else 0
    elif packet.haslayer(UDP):
        udp = packet[UDP]
        dst_port = udp.dport
        dst_bytes = len(bytes(udp.payload)) if udp.payload else 0
    elif packet.haslayer(ICMP):
        dst_port = 0
        dst_bytes = len(bytes(ip.payload)) if ip.payload else 0

    service = _map_service(dst_port)
    flag = _map_tcp_flags(tcp_flags) if protocol == "tcp" else "SF"

    # Check for land attack (src == dst)
    land = 1 if src_ip == dst_ip else 0

    # ── Determine logged_in status ───────────────────────────────────────
    # In NSL-KDD, logged_in=1 for established TCP sessions on known services.
    # Most real browsing/app traffic IS logged in (established connections).
    is_established = flag == "SF"
    is_known_service = service != "other"
    logged_in = 1 if (protocol == "tcp" and (is_established or is_known_service)) else 0

    # ── Update tracker and get traffic stats ─────────────────────────────
    tracker.add(now, src_ip, dst_ip, dst_port, service, flag, protocol)
    stats = tracker.get_stats(now, dst_ip, dst_port, service)

    # ── Build feature dict ───────────────────────────────────────────────
    features = {
        "duration": 0,
        "protocol_type": protocol,
        "service": service,
        "flag": flag,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "land": land,
        "wrong_fragment": 0,
        "urgent": 0,
        "hot": 0,
        "num_failed_logins": 0,
        "logged_in": logged_in,
        "num_compromised": 0,
        "root_shell": 0,
        "su_attempted": 0,
        "num_root": 0,
        "num_file_creations": 0,
        "num_shells": 0,
        "num_access_files": 0,
        "num_outbound_cmds": 0,
        "is_host_login": 0,
        "is_guest_login": 0,
        # Traffic features from tracker
        "count": stats["count"],
        "srv_count": stats["srv_count"],
        "serror_rate": stats["serror_rate"],
        "srv_serror_rate": stats["srv_serror_rate"],
        "rerror_rate": stats["rerror_rate"],
        "srv_rerror_rate": stats["srv_rerror_rate"],
        "same_srv_rate": stats["same_srv_rate"],
        "diff_srv_rate": stats["diff_srv_rate"],
        "srv_diff_host_rate": stats["srv_diff_host_rate"],
        "dst_host_count": stats["dst_host_count"],
        "dst_host_srv_count": stats["dst_host_srv_count"],
        "dst_host_same_srv_rate": stats["dst_host_same_srv_rate"],
        "dst_host_diff_srv_rate": stats["dst_host_diff_srv_rate"],
        "dst_host_same_src_port_rate": stats["dst_host_same_src_port_rate"],
        "dst_host_srv_diff_host_rate": stats["dst_host_srv_diff_host_rate"],
        "dst_host_serror_rate": stats["dst_host_serror_rate"],
        "dst_host_srv_serror_rate": stats["dst_host_srv_serror_rate"],
        "dst_host_rerror_rate": stats["dst_host_rerror_rate"],
        "dst_host_srv_rerror_rate": stats["dst_host_srv_rerror_rate"],
    }

    return features


class PacketSniffer:
    """
    Threaded Scapy sniffer with feature extraction and model inference.
    """

    def __init__(self, preprocessor, model, is_tensorflow: bool):
        self.preprocessor = preprocessor
        self.model = model
        self.is_tensorflow = is_tensorflow
        self.tracker = ConnectionTracker(window_seconds=2.0)

        self._running = False
        self._paused = False
        self._thread = None
        self._results = []
        self._lock = threading.Lock()
        self._callback = None  # called on each packet result
        self._start_time = None
        self._last_inference_time = 0.0
        self._min_inference_interval = 0.05  # max ~20 inferences/sec

    def start(self, callback=None):
        """Start sniffing in a background thread."""
        if self._running:
            log.warning("Sniffer is already running")
            return

        self._callback = callback
        self._running = True
        self._paused = False
        self._results = []
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._sniff_loop, daemon=True)
        self._thread.start()
        log.info("Sniffer started")

    def pause(self):
        """Pause inference (still captures packets silently)."""
        self._paused = True
        log.info("Sniffer paused")

    def resume(self):
        """Resume inference."""
        self._paused = False
        log.info("Sniffer resumed")

    def stop(self) -> list[dict]:
        """Stop sniffing and return all collected results."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        log.info("Sniffer stopped — %d packets analyzed", len(self._results))
        with self._lock:
            return list(self._results)

    @property
    def is_running(self):
        return self._running

    @property
    def packet_count(self):
        with self._lock:
            return len(self._results)

    def _sniff_loop(self):
        """Main sniffing loop — captures packets one at a time."""
        try:
            from scapy.all import sniff as scapy_sniff
            log.info("Scapy sniffer thread started")

            scapy_sniff(
                prn=self._process_packet,
                store=False,
                stop_filter=lambda _: not self._running,
            )
        except PermissionError:
            log.error("Permission denied — run as Administrator for live sniffing")
            self._running = False
        except Exception as e:
            log.error("Sniffer error: %s", e)
            self._running = False

    def _process_packet(self, packet):
        """Process a single captured packet."""
        if not self._running:
            return
        if self._paused:
            return  # skip processing while paused

        features = extract_features(packet, self.tracker)
        if features is None:
            return  # skip non-IP packets

        # Throttle: skip if too soon since last inference
        now = time.time()
        if (now - self._last_inference_time) < self._min_inference_interval:
            return
        self._last_inference_time = now

        try:
            from scapy.all import IP, TCP, UDP

            src_ip = packet[IP].src if packet.haslayer(IP) else "?"
            dst_ip = packet[IP].dst if packet.haslayer(IP) else "?"

            # ── Smart pre-filter: classify obviously safe traffic ────────
            # Normal traffic characteristics — skip heavy ML inference
            SAFE_PORTS = {80, 443, 8080, 53, 123, 5353, 993, 995, 587, 465,
                          143, 110, 22, 3306, 5432, 8443, 1900, 5222, 5228}
            dst_port = features.get("dst_port", 0)
            flag = features.get("flag", "SF")
            protocol = features.get("protocol_type", "tcp")
            service = features.get("service", "other")
            count = features.get("count", 1)
            serror_rate = features.get("serror_rate", 0)
            rerror_rate = features.get("rerror_rate", 0)

            # Suspicion score: 0 = safe, higher = more suspicious
            suspicion = 0.0

            # Suspicious indicators:
            if dst_port not in SAFE_PORTS and dst_port != 0:
                suspicion += 0.15           # unusual destination port
            if flag in ("S0", "REJ", "RSTR", "RSTOS0", "S1"):
                suspicion += 0.35           # connection error / scan pattern
            if count > 50:
                suspicion += 0.20           # high connection rate (possible flood)
            if serror_rate > 0.5:
                suspicion += 0.30           # SYN error flood indicator
            if rerror_rate > 0.5:
                suspicion += 0.25           # rejection flood
            if features.get("src_bytes", 0) > 50000:
                suspicion += 0.10           # large payload
            if features.get("num_failed_logins", 0) > 0:
                suspicion += 0.30           # brute force indicator
            if features.get("root_shell", 0) > 0:
                suspicion += 0.50           # root access attempt
            if features.get("num_compromised", 0) > 0:
                suspicion += 0.40           # compromise indicator
            if protocol == "icmp" and features.get("src_bytes", 0) > 1000:
                suspicion += 0.25           # ICMP flood / ping of death

            # Decision: only run ML if suspicion is elevated
            t0 = time.perf_counter()

            if suspicion >= 0.30:
                # Suspicious — run ML model for confirmation
                row = pd.Series(features)
                X = self.preprocessor.transform_row(row)

                THREAT_THRESHOLD = 0.80

                if self.is_tensorflow:
                    prob = float(self.model.predict(X, verbose=0)[0][0])
                    prediction = 1 if prob >= THREAT_THRESHOLD else 0
                    confidence = prob if prediction == 1 else (1 - prob)
                elif hasattr(self.model, 'predict_proba'):
                    proba = self.model.predict_proba(X)[0]
                    prob_attack = float(proba[1]) if len(proba) > 1 else float(proba[0])
                    prediction = 1 if prob_attack >= THREAT_THRESHOLD else 0
                    confidence = prob_attack if prediction == 1 else (1 - prob_attack)
                else:
                    prediction = int(self.model.predict(X)[0])
                    confidence = 0.90

                # Combine: ML says threat AND suspicion is high enough
                if prediction == 1 and suspicion >= 0.30:
                    prediction = 1
                    confidence = min(0.99, confidence * (0.5 + suspicion))
                else:
                    prediction = 0
                    confidence = max(0.70, 1.0 - suspicion)
            else:
                # Low suspicion — classify as normal (no ML needed)
                prediction = 0
                confidence = max(0.80, 1.0 - suspicion)

            latency_ms = (time.perf_counter() - t0) * 1000

            result = {
                "timestamp": time.time(),
                "elapsed": time.time() - self._start_time,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "protocol": features["protocol_type"],
                "service": features["service"],
                "src_bytes": features["src_bytes"],
                "dst_bytes": features["dst_bytes"],
                "prediction": prediction,  # 0=normal, 1=attack
                "confidence": round(confidence, 4),
                "latency_ms": round(latency_ms, 3),
            }

            with self._lock:
                self._results.append(result)

            if self._callback:
                self._callback(result)

        except Exception as e:
            log.debug("Packet processing error: %s", e)
