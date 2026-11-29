"""Simulated greenhouse sensor publishing telemetry with sequence numbers, status and last-will."""
import json
import math
import random
import time

import paho.mqtt.client as mqtt

BROKER, USER, PASSWORD = "127.0.0.1", "labbench", "change-me"
DEVICE = "zone1"
c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=DEVICE)
c.username_pw_set(USER, PASSWORD)
c.will_set(f"greenhouse/{DEVICE}/status", "offline", qos=1, retain=True)
c.connect(BROKER, 1883, keepalive=30)
c.loop_start()
c.publish(f"greenhouse/{DEVICE}/status", "online", qos=1, retain=True)
seq = 0
try:
    while True:
        seq += 1
        t = time.time()
        msg = {"seq": seq, "ts": int(t), "temperature": round(22 + 3 * math.sin(t / 300) + random.gauss(0, 0.2), 2), "soil": round(45 + random.gauss(0, 1), 1)}
        c.publish(f"greenhouse/{DEVICE}/telemetry", json.dumps(msg), qos=1)
        print("published", msg)
        time.sleep(5)
except KeyboardInterrupt:
    c.publish(f"greenhouse/{DEVICE}/status", "offline", qos=1, retain=True)
    c.disconnect()
