"""Subscribes to all greenhouse topics, de-duplicates QoS-1 repeats and detects gaps by sequence number."""
import json

import paho.mqtt.client as mqtt

BROKER, USER, PASSWORD = "127.0.0.1", "labbench", "change-me"
last_seq = {}


def on_message(client, userdata, msg):
    if msg.topic.endswith("/status"):
        print(f"[status] {msg.topic} = {msg.payload.decode()} (retained={msg.retain})")
        return
    data = json.loads(msg.payload)
    dev = msg.topic.split("/")[1]
    prev = last_seq.get(dev)
    if prev is not None and data["seq"] <= prev:
        print(f"duplicate from {dev} seq {data['seq']} ignored")
        return
    if prev is not None and data["seq"] > prev + 1:
        print(f"GAP: {data['seq'] - prev - 1} message(s) missing from {dev}")
    last_seq[dev] = data["seq"]
    print(dev, data)


c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
c.username_pw_set(USER, PASSWORD)
c.on_message = on_message
c.connect(BROKER, 1883)
c.subscribe("greenhouse/#", qos=1)
c.loop_forever()
