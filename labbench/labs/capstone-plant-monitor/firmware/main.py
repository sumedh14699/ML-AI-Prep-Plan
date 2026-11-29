# ESP32 MicroPython firmware for the plant monitor.
# Hardware: capacitive soil sensor on GPIO34 (ADC), DHT22 on GPIO4, pump MOSFET/relay on GPIO26, status LED on GPIO2.
import json
import time

import dht
import network
from machine import ADC, Pin, reset
from umqtt.simple import MQTTClient

WIFI_SSID, WIFI_PASS = "YOUR_SSID", "YOUR_PASSWORD"
BROKER, MQTT_USER, MQTT_PASS = "192.168.1.10", "zone1", "change-me"
DEVICE = "zone1"
DRY_RAW, WET_RAW = 3200, 1400  # calibrate for YOUR sensor and soil
DRY_THRESHOLD = 30  # percent
PUMP_MAX_MS = 20_000  # hard limit, never exceeded
COOLDOWN_MS = 30 * 60 * 1000
REPORT_S = 300

soil = ADC(Pin(34))
soil.atten(ADC.ATTN_11DB)
air = dht.DHT22(Pin(4))
pump = Pin(26, Pin.OUT, value=0)
led = Pin(2, Pin.OUT)
last_water = time.ticks_ms() - COOLDOWN_MS
seq = 0


def moisture_pct():
    raw = sorted(soil.read() for _ in range(9))[4]  # median of 9 reads
    return max(0, min(100, (DRY_RAW - raw) / (DRY_RAW - WET_RAW) * 100)), raw


def water(ms):
    global last_water
    ms = max(0, min(ms, PUMP_MAX_MS))
    if time.ticks_diff(time.ticks_ms(), last_water) < COOLDOWN_MS:
        return 0
    pump.on()
    time.sleep_ms(ms)
    pump.off()
    last_water = time.ticks_ms()
    return ms


def on_command(topic, msg):
    try:
        cmd = json.loads(msg)
        ran = water(int(cmd.get("pump_seconds", 0)) * 1000)  # firmware re-checks limits
        client.publish(("greenhouse/%s/events" % DEVICE).encode(), json.dumps({"pump_ms": ran, "requested": cmd}))
    except Exception as e:
        print("bad command", e)


def connect():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if not wlan.isconnected():
        wlan.connect(WIFI_SSID, WIFI_PASS)
        for _ in range(100):
            if wlan.isconnected():
                break
            time.sleep_ms(200)
    c = MQTTClient(DEVICE, BROKER, user=MQTT_USER, password=MQTT_PASS, keepalive=60)
    c.set_last_will(("greenhouse/%s/status" % DEVICE).encode(), b"offline", retain=True)
    c.set_callback(on_command)
    c.connect()
    c.publish(("greenhouse/%s/status" % DEVICE).encode(), b"online", retain=True)
    c.subscribe(("greenhouse/%s/cmd" % DEVICE).encode())
    return c


client = None
while True:
    try:
        if client is None:
            client = connect()
        led.on()
        seq += 1
        air.measure()
        pct, raw = moisture_pct()
        msg = {"seq": seq, "soil": round(pct, 1), "soil_raw": raw, "temperature": air.temperature(), "humidity": air.humidity()}
        if pct < DRY_THRESHOLD:
            msg["watered_ms"] = water(10_000)  # local, offline-safe rule
        client.publish(("greenhouse/%s/telemetry" % DEVICE).encode(), json.dumps(msg))
        led.off()
        end = time.ticks_add(time.ticks_ms(), REPORT_S * 1000)
        while time.ticks_diff(end, time.ticks_ms()) > 0:
            client.check_msg()  # handle commands between reports
            time.sleep_ms(500)
    except OSError as e:
        print("network error, retrying:", e)
        pump.off()
        client = None
        time.sleep(10)
    except Exception as e:
        print("fatal:", e)
        pump.off()
        time.sleep(5)
        reset()
