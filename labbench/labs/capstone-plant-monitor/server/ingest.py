"""MQTT → SQLite ingest with validation, de-duplication and simple anomaly alerts.

Usage:  python ingest.py      (needs Mosquitto running; edit BROKER/USER/PASSWORD)
"""
import json
import sqlite3
import time
from pathlib import Path

import paho.mqtt.client as mqtt
from pydantic import BaseModel, Field, ValidationError

BROKER, USER, PASSWORD = "127.0.0.1", "labbench", "change-me"
DB = sqlite3.connect(Path(__file__).with_name("plants.db"), check_same_thread=False)
DB.executescript(
    """
CREATE TABLE IF NOT EXISTS readings (device TEXT, seq INTEGER, ts INTEGER, soil REAL, temperature REAL, humidity REAL, watered_ms INTEGER,
                                     PRIMARY KEY (device, seq));
CREATE TABLE IF NOT EXISTS alerts (ts INTEGER, device TEXT, kind TEXT, detail TEXT);
"""
)


class Reading(BaseModel):
    seq: int = Field(ge=0)
    soil: float = Field(ge=0, le=100)
    temperature: float = Field(ge=-20, le=70)
    humidity: float = Field(ge=0, le=100)
    watered_ms: int = 0


def alert(device, kind, detail):
    DB.execute("INSERT INTO alerts VALUES (?,?,?,?)", (int(time.time()), device, kind, detail))
    print(f"ALERT [{device}] {kind}: {detail}")


def check(device):
    rows = DB.execute("SELECT soil, watered_ms FROM readings WHERE device=? ORDER BY seq DESC LIMIT 6", (device,)).fetchall()
    if len(rows) >= 3 and rows[1][1] and rows[0][0] <= rows[1][0] + 1:
        alert(device, "pump_no_effect", "watered but soil moisture did not rise: pump or sensor fault?")
    if len(rows) == 6 and len({round(r[0], 1) for r in rows}) == 1:
        alert(device, "stuck_sensor", "six identical soil readings in a row")


def on_message(client, userdata, msg):
    device = msg.topic.split("/")[1]
    try:
        r = Reading(**json.loads(msg.payload))
    except (ValidationError, json.JSONDecodeError) as e:
        alert(device, "invalid_message", str(e)[:200])
        return
    cur = DB.execute("INSERT OR IGNORE INTO readings VALUES (?,?,?,?,?,?,?)", (device, r.seq, int(time.time()), r.soil, r.temperature, r.humidity, r.watered_ms))
    DB.commit()
    if cur.rowcount:  # 0 means duplicate (QoS 1 redelivery)
        print(device, r.model_dump())
        check(device)


c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
c.username_pw_set(USER, PASSWORD)
c.on_message = on_message
c.connect(BROKER, 1883)
c.subscribe("greenhouse/+/telemetry", qos=1)
print("ingesting... Ctrl+C to stop")
c.loop_forever()
