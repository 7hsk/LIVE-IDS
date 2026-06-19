"""
exporter.py
===========
Generates a comprehensive session report in TXT format when sniffing stops.
Includes: session summary, threat breakdown, top talkers, and full packet log.
"""

import os
import time
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="[EXPORT] %(message)s")
log = logging.getLogger(__name__)

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")


def generate_report(results: list[dict]) -> str:
    """
    Generate a session report from the list of packet results.
    Returns the full path to the saved report file.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    now = datetime.now()
    filename = f"session_report_{now.strftime('%Y%m%d_%H%M%S')}.txt"
    filepath = os.path.join(REPORTS_DIR, filename)

    total = len(results)
    if total == 0:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("LIVE IDS SESSION REPORT\n")
            f.write("=" * 60 + "\n")
            f.write("No packets were captured during this session.\n")
        return filepath

    # ── Compute statistics ────────────────────────────────────────────────
    attacks = [r for r in results if r["prediction"] == 1]
    normals = [r for r in results if r["prediction"] == 0]
    n_attacks = len(attacks)
    n_normals = len(normals)
    attack_pct = (n_attacks / total) * 100 if total > 0 else 0

    # Latency stats
    latencies = [r["latency_ms"] for r in results]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    max_latency = max(latencies) if latencies else 0
    min_latency = min(latencies) if latencies else 0

    # Session duration
    if results:
        session_start = results[0]["timestamp"]
        session_end = results[-1]["timestamp"]
        duration_sec = session_end - session_start
    else:
        duration_sec = 0

    # Protocol breakdown
    protocols = {}
    for r in results:
        p = r.get("protocol", "unknown")
        protocols[p] = protocols.get(p, 0) + 1

    # Service breakdown
    services = {}
    for r in results:
        s = r.get("service", "unknown")
        services[s] = services.get(s, 0) + 1

    # Top source IPs (by threat count)
    threat_sources = {}
    for r in attacks:
        src = r.get("src_ip", "unknown")
        threat_sources[src] = threat_sources.get(src, 0) + 1
    top_threats = sorted(threat_sources.items(), key=lambda x: -x[1])[:10]

    # Top destination IPs targeted
    threat_targets = {}
    for r in attacks:
        dst = r.get("dst_ip", "unknown")
        threat_targets[dst] = threat_targets.get(dst, 0) + 1
    top_targets = sorted(threat_targets.items(), key=lambda x: -x[1])[:10]

    # ── Write report ──────────────────────────────────────────────────────
    lines = []
    w = lines.append

    w("╔" + "═" * 58 + "╗")
    w("║          LIVE IDS — SESSION REPORT                       ║")
    w("╚" + "═" * 58 + "╝")
    w("")
    w(f"  Generated     : {now.strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"  Session Length : {duration_sec:.1f} seconds")
    w(f"  Model          : Advanced Deep Neural Network (ResNet-MLP)")
    w("")

    w("─" * 60)
    w("  📊 SUMMARY")
    w("─" * 60)
    w(f"  Total Packets Analyzed : {total:,}")
    w(f"  Normal Traffic         : {n_normals:,} ({100 - attack_pct:.1f}%)")
    w(f"  Threats Detected       : {n_attacks:,} ({attack_pct:.1f}%)")
    w(f"  Avg Inference Latency  : {avg_latency:.3f} ms")
    w(f"  Min / Max Latency      : {min_latency:.3f} ms / {max_latency:.3f} ms")
    if duration_sec > 0:
        w(f"  Throughput             : {total / duration_sec:.1f} packets/sec")
    w("")

    w("─" * 60)
    w("  🌐 PROTOCOL BREAKDOWN")
    w("─" * 60)
    for proto, cnt in sorted(protocols.items(), key=lambda x: -x[1]):
        bar = "█" * int((cnt / total) * 30)
        w(f"  {proto:<10} : {cnt:>6} ({cnt/total*100:5.1f}%) {bar}")
    w("")

    w("─" * 60)
    w("  🔧 SERVICE BREAKDOWN (top 15)")
    w("─" * 60)
    for svc, cnt in sorted(services.items(), key=lambda x: -x[1])[:15]:
        bar = "█" * int((cnt / total) * 30)
        w(f"  {svc:<20} : {cnt:>6} ({cnt/total*100:5.1f}%) {bar}")
    w("")

    if top_threats:
        w("─" * 60)
        w("  🚨 TOP THREAT SOURCES (by attack count)")
        w("─" * 60)
        for ip, cnt in top_threats:
            w(f"  {ip:<20} : {cnt:>4} attacks")
        w("")

    if top_targets:
        w("─" * 60)
        w("  🎯 TOP TARGETED DESTINATIONS")
        w("─" * 60)
        for ip, cnt in top_targets:
            w(f"  {ip:<20} : {cnt:>4} threats")
        w("")

    # Confidence distribution
    if attacks:
        confidences = [r["confidence"] for r in attacks]
        avg_conf = sum(confidences) / len(confidences)
        w("─" * 60)
        w("  🎯 THREAT CONFIDENCE")
        w("─" * 60)
        w(f"  Average Threat Confidence : {avg_conf:.2%}")
        high_conf = sum(1 for c in confidences if c >= 0.9)
        med_conf = sum(1 for c in confidences if 0.7 <= c < 0.9)
        low_conf = sum(1 for c in confidences if c < 0.7)
        w(f"  High (>=90%)              : {high_conf}")
        w(f"  Medium (70-89%)           : {med_conf}")
        w(f"  Low (<70%)                : {low_conf}")
        w("")

    # Last 50 threat entries
    if attacks:
        w("─" * 60)
        w("  📋 RECENT THREATS (last 50)")
        w("─" * 60)
        w(f"  {'#':<5} {'Source IP':<18} {'Dest IP':<18} {'Proto':<6} {'Service':<12} {'Conf':<8}")
        w("  " + "-" * 67)
        for i, r in enumerate(attacks[-50:], 1):
            w(f"  {i:<5} {r.get('src_ip','?'):<18} {r.get('dst_ip','?'):<18} "
              f"{r.get('protocol','?'):<6} {r.get('service','?'):<12} "
              f"{r.get('confidence', 0):.2%}")
        w("")

    w("─" * 60)
    w("  END OF REPORT")
    w("─" * 60)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    log.info("Report saved to %s", filepath)
    return filepath


def get_report_content(filepath: str) -> str:
    """Read and return the content of a report file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()
