"""
DeepGuard Live — PyQt5 Desktop IDS Dashboard
=============================================
Optimized for low resource usage with batched UI updates.
"""
import sys, os, time, io
from datetime import datetime
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QTableWidget,
    QTableWidgetItem, QTextEdit, QHeaderView, QMessageBox
)
import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

# ── Theme ────────────────────────────────────────────────────────────────────
BG     = "#0b0f19"; CARD   = "#111827"; BORDER = "#1e293b"
T1     = "#f0f1f3"; T2     = "#9aa0ad"; T3     = "#5c6370"
ACCENT = "#818cf8"; SAFE   = "#34d399"; THREAT = "#f87171"; WARN = "#fbbf24"

CSS = f"""
QMainWindow {{ background:{BG}; }}
QLabel {{ color:{T1}; border:none; }}
QFrame {{ border:1px solid {BORDER}; border-radius:8px; background:{CARD}; }}
QPushButton {{ font-weight:bold; font-size:11px; padding:8px 18px; border-radius:6px; border:none; }}
QTextEdit {{ background:#0a0e17; color:{T2}; font-family:Consolas; font-size:10px;
             border:1px solid {BORDER}; border-radius:4px; }}
QTableWidget {{ background:#0a0e17; color:{T2}; font-family:Consolas; font-size:10px;
               border:1px solid {BORDER}; gridline-color:{BORDER}; }}
QTableWidget::item {{ padding:2px 6px; }}
QHeaderView::section {{ background:{CARD}; color:{T3}; font-size:9px; font-weight:bold;
                        border:1px solid {BORDER}; padding:4px; }}
QStatusBar {{ background:{CARD}; color:{T2}; border-top:1px solid {BORDER}; }}
"""


# ═══════════════════════════════════════════════════════════════════════════════
class LiveChart(FigureCanvasQTAgg):
    def __init__(self):
        self.fig = Figure(figsize=(5, 2.2), facecolor=BG)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.nd = deque(maxlen=25)
        self.td = deque(maxlen=25)
        self.lb = deque(maxlen=25)
        self._style()

    def _style(self):
        self.ax.set_facecolor("#0d1117")
        self.ax.tick_params(colors=T3, labelsize=7)
        for s in self.ax.spines.values(): s.set_color(BORDER)
        self.ax.set_ylabel("Pkts", color=T3, fontsize=8)

    def push(self, n, t):
        self.lb.append(datetime.now().strftime("%H:%M:%S"))
        self.nd.append(n); self.td.append(t)
        self.ax.clear(); self._style()
        x = range(len(self.lb))
        self.ax.fill_between(x, self.nd, alpha=0.12, color=SAFE)
        self.ax.plot(x, self.nd, color=SAFE, lw=1.2, label="Normal")
        self.ax.fill_between(x, self.td, alpha=0.12, color=THREAT)
        self.ax.plot(x, self.td, color=THREAT, lw=1.2, label="Threat")
        self.ax.legend(fontsize=7, loc="upper left", facecolor=CARD,
                       labelcolor=T2, edgecolor=BORDER)
        if len(self.lb) > 6:
            step = max(1, len(self.lb) // 6)
            self.ax.set_xticks(range(0, len(self.lb), step))
            self.ax.set_xticklabels(list(self.lb)[::step], fontsize=6, color=T3)
        self.fig.tight_layout(pad=0.5)
        self.draw_idle()


# ═══════════════════════════════════════════════════════════════════════════════
class SnifferWorker(QThread):
    """Runs sniffer, buffers results, emits batches via timer."""
    batch_signal = pyqtSignal(list)   # emits list of dicts
    error_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.sniffer = None
        self._buffer = []
        self._buf_lock = __import__('threading').Lock()

    def run(self):
        try:
            from src.preprocessor import IDSPreprocessor
            from src.deep_model import load_model
            from src.sniffer import PacketSniffer

            preprocessor = IDSPreprocessor.load()
            model, is_tf = load_model()
            self.sniffer = PacketSniffer(preprocessor, model, is_tf)

            def on_result(result):
                with self._buf_lock:
                    self._buffer.append(result)

            self.sniffer.start(callback=on_result)

            # Flush buffer to UI at ~4 fps (every 250ms)
            while self.sniffer.is_running:
                self.msleep(250)
                self._flush()

            self._flush()  # flush remaining

        except Exception as e:
            self.error_signal.emit(str(e))

    def _flush(self):
        with self._buf_lock:
            if not self._buffer:
                return
            batch = self._buffer.copy()
            self._buffer.clear()
        self.batch_signal.emit(batch)

    def pause(self):
        if self.sniffer:
            self.sniffer.pause()

    def resume(self):
        if self.sniffer:
            self.sniffer.resume()

    def stop(self):
        if self.sniffer:
            return self.sniffer.stop()
        return []


# ═══════════════════════════════════════════════════════════════════════════════
class StatCard(QFrame):
    def __init__(self, icon, label, color=T1):
        super().__init__()
        self.setFixedHeight(64)
        h = QHBoxLayout(self); h.setContentsMargins(12,6,12,6); h.setSpacing(10)
        ic = QLabel(icon); ic.setFont(QFont("Segoe UI Emoji", 16)); ic.setStyleSheet("border:none;")
        self.val = QLabel("0"); self.val.setFont(QFont("Inter", 18, QFont.Bold))
        self.val.setStyleSheet(f"color:{color}; border:none;")
        lbl = QLabel(label); lbl.setFont(QFont("Inter", 8)); lbl.setStyleSheet(f"color:{T3}; border:none;")
        col = QVBoxLayout(); col.setSpacing(0); col.addWidget(self.val); col.addWidget(lbl)
        h.addWidget(ic); h.addLayout(col); h.addStretch()

    def set(self, v): self.val.setText(str(v))


# ═══════════════════════════════════════════════════════════════════════════════
class DeepGuardLiveApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("DeepGuard Live — Real-Time Network IDS")
        self.setGeometry(50, 50, 1320, 760)
        self.setStyleSheet(CSS)

        self.worker = None
        self.start_time = None
        self.total = self.normals = self.threats = 0
        self.bucket_n = self.bucket_t = 0
        self.is_paused = False
        self._pending_threats = []   # buffered threat log entries

        self._build_ui()

        self.tick = QTimer()
        self.tick.timeout.connect(self._update_clock)
        self.chart_tick = QTimer()
        self.chart_tick.timeout.connect(self._flush_chart)

    # ── UI ──────────────────────────────────────────────────────────────────
    def _build_ui(self):
        w = QWidget(); self.setCentralWidget(w)
        root = QVBoxLayout(w); root.setSpacing(8); root.setContentsMargins(12,8,12,8)

        # Header
        hdr = QHBoxLayout()
        brand = QLabel("🛡  DeepGuard Live")
        brand.setFont(QFont("Inter", 14, QFont.Bold))
        brand.setStyleSheet(f"color:{ACCENT};")

        self.btn_start = self._mkbtn("▶  START SNIFFING",
            "background:qlineargradient(x1:0,y1:0,x2:1,y2:1,"
            "stop:0 #059669,stop:1 #10b981); color:white;")
        self.btn_start.clicked.connect(self.start_sniffing)

        self.btn_pause = self._mkbtn("⏸  PAUSE",
            f"background:rgba(251,191,36,0.15); color:{WARN}; border:1px solid {WARN};")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)

        self.btn_export = self._mkbtn("⇓  STOP & EXPORT",
            "background:qlineargradient(x1:0,y1:0,x2:1,y2:1,"
            "stop:0 #6366f1,stop:1 #818cf8); color:white;")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.stop_and_export)

        self.lbl_status = QLabel("● OFFLINE")
        self.lbl_status.setFont(QFont("Inter", 9, QFont.Bold))
        self.lbl_status.setStyleSheet(f"color:{T3};")
        self.lbl_clock = QLabel("00:00:00")
        self.lbl_clock.setFont(QFont("Consolas", 13, QFont.Bold))
        self.lbl_clock.setStyleSheet(f"color:{T2};")

        hdr.addWidget(brand); hdr.addSpacing(20)
        for b in [self.btn_start, self.btn_pause, self.btn_export]: hdr.addWidget(b)
        hdr.addStretch(); hdr.addWidget(self.lbl_status); hdr.addSpacing(12); hdr.addWidget(self.lbl_clock)
        root.addLayout(hdr)

        # Stats
        row = QHBoxLayout(); row.setSpacing(8)
        self.s_total  = StatCard("📊","PACKETS", T1)
        self.s_normal = StatCard("✅","NORMAL",  SAFE)
        self.s_threat = StatCard("⚠️","THREATS", THREAT)
        self.s_pps    = StatCard("⏱️","PKT/SEC", WARN)
        for c in [self.s_total, self.s_normal, self.s_threat, self.s_pps]: row.addWidget(c)
        root.addLayout(row)

        # Middle: Chart + Threat Log
        mid = QHBoxLayout(); mid.setSpacing(8)

        cf = QFrame(); cl = QVBoxLayout(cf); cl.setContentsMargins(8,4,8,4)
        ch = QLabel("  Live Traffic"); ch.setFont(QFont("Inter",10,QFont.Bold)); ch.setStyleSheet(f"color:{T1};border:none;")
        self.chart = LiveChart()
        cl.addWidget(ch); cl.addWidget(self.chart)

        lf = QFrame(); ll = QVBoxLayout(lf); ll.setContentsMargins(8,4,8,4)
        lr = QHBoxLayout()
        lh = QLabel("  Threat Log"); lh.setFont(QFont("Inter",10,QFont.Bold)); lh.setStyleSheet(f"color:{T1};border:none;")
        self.lbl_lc = QLabel("0"); self.lbl_lc.setFont(QFont("Consolas",9)); self.lbl_lc.setStyleSheet(f"color:{T3};border:none;")
        lr.addWidget(lh); lr.addStretch(); lr.addWidget(self.lbl_lc)
        self.threat_log = QTextEdit(); self.threat_log.setReadOnly(True)
        ll.addLayout(lr); ll.addWidget(self.threat_log)

        mid.addWidget(cf, 3); mid.addWidget(lf, 2)
        root.addLayout(mid, 1)

        # Bottom: Table
        tf = QFrame(); tf.setMaximumHeight(190)
        tl = QVBoxLayout(tf); tl.setContentsMargins(8,4,8,4)
        tr = QHBoxLayout()
        th = QLabel("  Recent Packets"); th.setFont(QFont("Inter",10,QFont.Bold)); th.setStyleSheet(f"color:{T1};border:none;")
        self.lbl_tc = QLabel("0"); self.lbl_tc.setFont(QFont("Consolas",9)); self.lbl_tc.setStyleSheet(f"color:{T3};border:none;")
        tr.addWidget(th); tr.addStretch(); tr.addWidget(self.lbl_tc)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["#","Source","Destination","Proto","Service","Verdict","Conf"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        tl.addLayout(tr); tl.addWidget(self.table)
        root.addWidget(tf)

        self.statusBar().showMessage("Ready — press START SNIFFING (run as Administrator)")

    @staticmethod
    def _mkbtn(text, css):
        b = QPushButton(text); b.setStyleSheet(css); b.setCursor(Qt.PointingHandCursor); return b

    # ── Actions ─────────────────────────────────────────────────────────────
    def start_sniffing(self):
        self.total = self.normals = self.threats = 0
        self.bucket_n = self.bucket_t = 0
        self.is_paused = False
        self.start_time = time.time()
        self.table.setRowCount(0)
        self.threat_log.clear()
        self._pending_threats.clear()
        for s in [self.s_total, self.s_normal, self.s_threat, self.s_pps]: s.set("0")
        self.lbl_lc.setText("0"); self.lbl_tc.setText("0")

        self.worker = SnifferWorker()
        self.worker.batch_signal.connect(self._on_batch, Qt.QueuedConnection)
        self.worker.error_signal.connect(self._on_error, Qt.QueuedConnection)
        self.worker.start()

        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("⏸  PAUSE")
        self.btn_pause.setStyleSheet(f"background:rgba(251,191,36,0.15); color:{WARN}; border:1px solid {WARN};")
        self.btn_export.setEnabled(True)
        self.lbl_status.setText("● LIVE"); self.lbl_status.setStyleSheet(f"color:{SAFE};")
        self.tick.start(1000)
        self.chart_tick.start(3000)  # chart every 3s
        self.statusBar().showMessage("Sniffing live traffic…")

    def toggle_pause(self):
        if not self.worker:
            return
        if self.is_paused:
            # Resume
            self.is_paused = False
            self.worker.resume()
            self.btn_pause.setText("⏸  PAUSE")
            self.btn_pause.setStyleSheet(f"background:rgba(251,191,36,0.15); color:{WARN}; border:1px solid {WARN};")
            self.lbl_status.setText("● LIVE"); self.lbl_status.setStyleSheet(f"color:{SAFE};")
            self.statusBar().showMessage("Sniffing resumed")
        else:
            # Pause
            self.is_paused = True
            self.worker.pause()
            self.btn_pause.setText("▶  RESUME")
            self.btn_pause.setStyleSheet(f"background:rgba(52,211,153,0.15); color:{SAFE}; border:1px solid {SAFE};")
            self.lbl_status.setText("● PAUSED"); self.lbl_status.setStyleSheet(f"color:{WARN};")
            self.statusBar().showMessage("Sniffer paused — click RESUME to continue")

    def stop_and_export(self):
        results = []
        if self.worker:
            results = self.worker.stop() or []
            self.worker.quit(); self.worker.wait(3000)
        self._ui_stopped()
        try:
            from src.exporter import generate_report
            path = generate_report(results)
            self.statusBar().showMessage(f"Report saved → {path}")
            ans = QMessageBox.question(self, "Report Generated",
                f"Report saved to:\n{path}\n\nOpen it?", QMessageBox.Yes | QMessageBox.No)
            if ans == QMessageBox.Yes:
                os.startfile(path)
        except Exception as e:
            self.statusBar().showMessage(f"Export error: {e}")

    def _ui_stopped(self):
        self.tick.stop(); self.chart_tick.stop()
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.is_paused = False
        self.lbl_status.setText("● OFFLINE"); self.lbl_status.setStyleSheet(f"color:{T3};")

    # ── Batch handler (runs on Qt thread, called ~4x/sec) ───────────────────
    def _on_batch(self, batch):
        """Process a batch of packets at once — much cheaper than per-packet."""
        self.table.setUpdatesEnabled(False)

        for pkt in batch:
            self.total += 1
            threat = pkt.get("prediction", 0) == 1
            if threat:
                self.threats += 1; self.bucket_t += 1
            else:
                self.normals += 1; self.bucket_n += 1

            # Table: insert only last 5 packets of batch (avoid flooding)
            if self.table.rowCount() >= 30:
                self.table.removeRow(self.table.rowCount() - 1)
            self.table.insertRow(0)
            cells = [
                str(self.total), pkt.get("src_ip","?"), pkt.get("dst_ip","?"),
                pkt.get("protocol","?"), pkt.get("service","?"),
                "THREAT" if threat else "SAFE",
                f"{pkt.get('confidence',0)*100:.0f}%",
            ]
            for col, txt in enumerate(cells):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 5:
                    item.setForeground(QColor(THREAT if threat else SAFE))
                    item.setFont(QFont("Inter", 9, QFont.Bold))
                self.table.setItem(0, col, item)

            # Buffer threat log entries
            if threat:
                ts = datetime.now().strftime("%H:%M:%S")
                c  = pkt.get("confidence", 0) * 100
                self._pending_threats.append(
                    f'<span style="color:{T3}">[{ts}]</span> '
                    f'<span style="color:{THREAT}">{pkt.get("src_ip","?")}</span> → '
                    f'{pkt.get("dst_ip","?")} | {pkt.get("protocol","?")}/{pkt.get("service","?")} | {c:.0f}%')

        self.table.setUpdatesEnabled(True)

        # Flush threat log (all at once)
        if self._pending_threats:
            for entry in self._pending_threats[-10:]:  # max 10 entries per flush
                self.threat_log.append(entry)
            self._pending_threats.clear()
            # Trim log
            while self.threat_log.document().blockCount() > 40:
                cur = self.threat_log.textCursor()
                cur.movePosition(cur.Start); cur.select(cur.BlockUnderCursor)
                cur.removeSelectedText(); cur.deleteChar()

        # Update stat cards (once per batch)
        elapsed = max(time.time() - self.start_time, 0.1)
        self.s_total.set(f"{self.total:,}")
        self.s_normal.set(f"{self.normals:,}")
        self.s_threat.set(f"{self.threats:,}")
        self.s_pps.set(round(self.total / elapsed, 1))
        self.lbl_tc.setText(str(self.total))
        self.lbl_lc.setText(str(self.threats))

    def _on_error(self, msg):
        self._ui_stopped()
        self.statusBar().showMessage(f"Error: {msg}")
        QMessageBox.critical(self, "Sniffer Error",
            f"Failed to start sniffer:\n\n{msg}\n\nMake sure to run as Administrator.")

    def _update_clock(self):
        if not self.start_time: return
        s = int(time.time() - self.start_time)
        self.lbl_clock.setText(f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}")

    def _flush_chart(self):
        self.chart.push(self.bucket_n, self.bucket_t)
        self.bucket_n = self.bucket_t = 0

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.stop(); self.worker.quit(); self.worker.wait(2000)
        super().closeEvent(event)


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 9))
    win = DeepGuardLiveApp()
    win.show()
    sys.exit(app.exec_())
