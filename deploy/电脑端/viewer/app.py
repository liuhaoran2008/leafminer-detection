# -*- coding: utf-8 -*-
"""
viewer/app.py
电脑端结果查看系统（Flask）。

功能：
  1. 接收树莓派推理端上报的检测结果（标注图 + 检测框 + 置信度）
  2. Web 页面实时展示最新检测、历史记录、统计面板
  3. 人工复核（确认 / 误检），统计准确率，降低错误率
  4. 后台结果导出（CSV / JSON / 标注图压缩包）

运行：
  python app.py
  浏览器打开 http://localhost:8080 （或 本机局域网IP:8080）

依赖：
  pip install flask
"""
import io
import os
import csv
import json
import time
import sqlite3
import zipfile
import datetime

import config
from flask import Flask, request, jsonify, render_template, send_file, send_from_directory

app = Flask(__name__)

# 确保数据目录存在
os.makedirs(config.IMAGE_DIR, exist_ok=True)


# ---------------- 数据库 ----------------
def get_db():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS records (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            device       TEXT DEFAULT '树莓派',
            timestamp    REAL,                 -- Unix 时间戳
            image_path   TEXT,                 -- 标注图相对路径
            detections   TEXT,                 -- JSON 检测框列表
            status       TEXT DEFAULT 'pending', -- pending/confirmed/false_alarm
            note         TEXT DEFAULT ''
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


# ---------------- 工具 ----------------
def now_str(ts=None):
    ts = ts or time.time()
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def filter_detections(detections, conf_threshold):
    """按置信度阈值过滤检测框（降低错误率：丢弃低置信度误检）。"""
    return [d for d in detections if float(d.get("conf", 0)) >= conf_threshold]


# ---------------- 上报接口（树莓派调用） ----------------
@app.route("/api/result", methods=["POST"])
def receive_result():
    """接收树莓派推理结果。

    multipart/form-data:
        image      : 标注图（jpg/png）
        device     : 设备名
        timestamp  : Unix 时间戳（可选）
        detections : JSON 字符串 [{cls,conf,x1,y1,x2,y2}, ...]
    """
    try:
        image_file = request.files.get("image")
        detections = json.loads(request.form.get("detections", "[]"))
        device = request.form.get("device", "树莓派")
        ts = float(request.form.get("timestamp", time.time()))

        # 保存标注图
        img_name = f"{int(ts * 1000)}.jpg"
        img_path = os.path.join(config.IMAGE_DIR, img_name)
        if image_file:
            image_file.save(img_path)
        else:
            img_path = ""

        conn = get_db()
        cur = conn.execute(
            "INSERT INTO records (device, timestamp, image_path, detections, status) "
            "VALUES (?, ?, ?, ?, 'pending')",
            (device, ts, os.path.basename(img_path) if img_path else "",
             json.dumps(detections, ensure_ascii=False)),
        )
        conn.commit()
        rid = cur.lastrowid
        conn.close()
        return jsonify({"ok": True, "id": rid, "time": now_str(ts)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


# ---------------- 查询接口 ----------------
@app.route("/api/results", methods=["GET"])
def list_results():
    """历史结果列表。支持分页与状态/设备过滤。"""
    conn = get_db()
    page = max(1, int(request.args.get("page", 1)))
    per = min(100, int(request.args.get("per", 20)))
    status = request.args.get("status", "")
    device = request.args.get("device", "")
    conf = float(request.args.get("conf", config.DEFAULT_CONF_THRESHOLD))

    where = []
    params = []
    if status:
        where.append("status=?")
        params.append(status)
    if device:
        where.append("device=?")
        params.append(device)
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    total = conn.execute(f"SELECT COUNT(*) c FROM records {where_sql}", params).fetchone()["c"]
    rows = conn.execute(
        f"SELECT * FROM records {where_sql} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
        params + [per, (page - 1) * per],
    ).fetchall()

    items = []
    for r in rows:
        dets = json.loads(r["detections"] or "[]")
        filtered = filter_detections(dets, conf)
        items.append({
            "id": r["id"],
            "device": r["device"],
            "time": now_str(r["timestamp"]),
            "status": r["status"],
            "note": r["note"],
            "num_det": len(filtered),
            "max_conf": round(max([d.get("conf", 0) for d in filtered], default=0), 3),
            "image": f"/api/image/{r['id']}" if r["image_path"] else None,
            "detections": filtered,
        })
    conn.close()
    return jsonify({"ok": True, "total": total, "page": page, "per": per, "items": items})


@app.route("/api/stats", methods=["GET"])
def stats():
    """统计面板：总数、检出数、准确率、置信度分布、时间趋势、设备列表。"""
    conn = get_db()
    conf = float(request.args.get("conf", config.DEFAULT_CONF_THRESHOLD))

    total = conn.execute("SELECT COUNT(*) c FROM records").fetchone()["c"]
    rows = conn.execute("SELECT device, timestamp, detections, status FROM records").fetchall()

    det_count = 0
    conf_hist = [0] * 5  # 0.0-0.2,0.2-0.4,0.4-0.6,0.6-0.8,0.8-1.0
    daily = {}
    confirmed = 0
    false_alarm = 0
    pending = 0
    devices = set()

    for r in rows:
        devices.add(r["device"])
        day = datetime.datetime.fromtimestamp(r["timestamp"]).strftime("%m-%d")
        daily[day] = daily.get(day, 0) + 1
        if r["status"] == "confirmed":
            confirmed += 1
        elif r["status"] == "false_alarm":
            false_alarm += 1
        else:
            pending += 1
        for d in filter_detections(json.loads(r["detections"] or "[]"), conf):
            det_count += 1
            c = float(d.get("conf", 0))
            idx = min(4, int(c // 0.2))
            conf_hist[idx] += 1

    reviewed = confirmed + false_alarm
    accuracy = (confirmed / reviewed * 100) if reviewed > 0 else None

    conn.close()
    return jsonify({
        "ok": True,
        "total": total,
        "det_count": det_count,
        "confirmed": confirmed,
        "false_alarm": false_alarm,
        "pending": pending,
        "reviewed": reviewed,
        "accuracy": round(accuracy, 1) if accuracy is not None else None,
        "devices": sorted(devices),
        "conf_hist": conf_hist,
        "daily": [{"date": k, "count": v} for k, v in sorted(daily.items())],
    })


@app.route("/api/image/<int:rid>", methods=["GET"])
def get_image(rid):
    """返回指定记录的标注图。"""
    conn = get_db()
    r = conn.execute("SELECT image_path FROM records WHERE id=?", (rid,)).fetchone()
    conn.close()
    if not r or not r["image_path"]:
        return "not found", 404
    path = os.path.join(config.IMAGE_DIR, os.path.basename(r["image_path"]))
    if not os.path.exists(path):
        return "not found", 404
    return send_file(path)


# ---------------- 复核（降低错误率） ----------------
@app.route("/api/review/<int:rid>", methods=["POST"])
def review(rid):
    """人工复核：标记为确认检出 / 误检，可附备注。"""
    data = request.get_json(force=True, silent=True) or {}
    status = data.get("status", "pending")
    note = data.get("note", "")
    if status not in ("pending", "confirmed", "false_alarm"):
        return jsonify({"ok": False, "error": "invalid status"}), 400
    conn = get_db()
    conn.execute("UPDATE records SET status=?, note=? WHERE id=?", (status, note, rid))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


# ---------------- 导出 ----------------
@app.route("/api/export", methods=["GET"])
def export():
    """导出后台结果：format=csv 或 json。"""
    fmt = request.args.get("format", "csv")
    conf = float(request.args.get("conf", config.DEFAULT_CONF_THRESHOLD))
    conn = get_db()
    rows = conn.execute("SELECT * FROM records ORDER BY timestamp").fetchall()
    conn.close()

    if fmt == "json":
        data = []
        for r in rows:
            dets = filter_detections(json.loads(r["detections"] or "[]"), conf)
            data.append({
                "id": r["id"], "device": r["device"],
                "time": now_str(r["timestamp"]), "status": r["status"],
                "note": r["note"], "detections": dets,
            })
        buf = io.BytesIO(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
        buf.seek(0)
        return send_file(buf, mimetype="application/json",
                         as_attachment=True,
                         download_name="检测结果.json")

    # CSV
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "设备", "时间", "状态", "备注", "检出数", "最大置信度", "检测框(JSON)"])
    for r in rows:
        dets = filter_detections(json.loads(r["detections"] or "[]"), conf)
        writer.writerow([
            r["id"], r["device"], now_str(r["timestamp"]), r["status"], r["note"],
            len(dets),
            round(max([d.get("conf", 0) for d in dets], default=0), 3),
            json.dumps(dets, ensure_ascii=False),
        ])
    data = buf.getvalue().encode("utf-8-sig")
    buf = io.BytesIO(data)
    buf.seek(0)
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                     download_name="检测结果.csv")


@app.route("/api/export_images", methods=["GET"])
def export_images():
    """导出所有标注图为压缩包（zip）。"""
    conn = get_db()
    rows = conn.execute("SELECT id, image_path FROM records WHERE image_path != ''").fetchall()
    conn.close()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for r in rows:
            p = os.path.join(config.IMAGE_DIR, os.path.basename(r["image_path"]))
            if os.path.exists(p):
                zf.write(p, f"{r['id']}_{os.path.basename(p)}")
    buf.seek(0)
    return send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name="检测标注图.zip")


# ---------------- 页面 ----------------
@app.route("/")
def index():
    return render_template("index.html", conf_threshold=config.DEFAULT_CONF_THRESHOLD)


if __name__ == "__main__":
    print("=" * 50)
    print(f"  电脑端结果查看系统已启动")
    print(f"  本机访问   : http://localhost:{config.PORT}")
    print(f"  局域网访问 : http://<本机IP>:{config.PORT}")
    print(f"  数据目录   : {config.DATA_DIR}")
    print("=" * 50)
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
