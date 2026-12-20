# -*- coding: utf-8 -*-
"""训练实时本地服务: / 供 live HTML, /data 供动态快照(实时逐epoch进度 + 已完成run)。
同源 fetch 无 CORS 问题。用法: python live_server.py  (默认端口 8766)
训练侧需设 LIVE_LOG_DIR=results/live 才会吐逐epoch进度; 已完成 run 从 runs_2d/runs_thesis 读。
"""
import json
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ASSETS, RESULTS_DIR, FIG_DIR  # noqa: E402

LIVE = RESULTS_DIR / "live"
R2D = RESULTS_DIR / "runs_2d"
R1D = RESULTS_DIR / "runs_thesis"
MODELS = ["cnn_cfc_ts_attn", "cnn_cfc_ts_noattn", "cnn2d_cfc_ts_attn", "cnn2d_cfc_ts_noattn",
          "cnn2d1d_cfc_ts_attn", "cnn2d_flatten16_cfc_ts_attn", "cnn2d_flatten16_cfc_ts_noattn",
          "cnn_lstm_attn", "cnn_lstm_noattn", "cnn2d_lstm_attn", "cnn2d_lstm_noattn"]
HTML = FIG_DIR / "02_model" / "training_live.html"
PORT = 8766
_cache = {}


def read_completed(fp):
    mt = fp.stat().st_mtime
    key = str(fp)
    if key in _cache and _cache[key][0] == mt:
        return _cache[key][1]
    r = json.load(open(fp, encoding="utf-8"))
    d = {"history": r["history"], "attn": r.get("attn_mean"), "pred": r["pred_test"],
         "y": r["y_test"], "dates": r["test_dates"], "ic": r["metrics"]["ic"],
         "acc": r["metrics"]["dir_acc"], "cum_lo": r["backtest"].get("cum_ret_lo"),
         "best_ep": r["best_epoch"], "params": r["n_params"],
         "time": r["train_time_s"], "status": "done"}
    _cache[key] = (mt, d)
    return d


def snapshot():
    data = {}
    for m in MODELS:
        src = R2D if m.startswith("cnn2d") else R1D
        for code in ASSETS:
            for seed in (42, 7, 2024):
                tag = f"{m}__{code}__{seed}"
                comp = src / f"{tag}.json"
                live = LIVE / f"{tag}.json"
                d = dict(read_completed(comp)) if comp.exists() else None
                if live.exists():
                    try:
                        lv = json.load(open(live, encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        lv = None
                    if lv:
                        if d is None:
                            d = {"history": [], "attn": None, "pred": None, "y": None,
                                 "dates": None, "ic": None, "acc": None, "cum_lo": None,
                                 "best_ep": None, "params": lv.get("n_params"),
                                 "time": lv.get("train_time_s"), "status": "training"}
                        d["history"] = lv.get("history", d["history"])
                        d["status"] = lv.get("status", "training")
                        d["ep"] = lv.get("ep")
                        d["time"] = lv.get("train_time_s", d["time"])
                        if lv.get("ic") is not None:
                            d.update(ic=lv["ic"], acc=lv.get("acc"),
                                     cum_lo=lv.get("cum_lo"), best_ep=lv.get("best_epoch"))
                if d is not None:
                    data[tag] = d
    return data


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/data"):
            self._send(json.dumps(snapshot(), ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
        else:
            self._send(HTML.read_bytes(), "text/html; charset=utf-8")


if __name__ == "__main__":
    LIVE.mkdir(parents=True, exist_ok=True)
    print(f"serving http://127.0.0.1:{PORT}  (HTML={HTML.name})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()