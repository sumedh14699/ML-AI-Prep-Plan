# Capstone 1: smart plant monitor

```
firmware/main.py      MicroPython for ESP32 (sensors, safe watering, MQTT)
server/ingest.py      MQTT → SQLite with validation, de-duplication and 15-minute aggregates
server/assistant.py   Local LLM agent with tools over the database + plant-care notes
docs/plant-care.md    Knowledge for the assistant (add your own)
```

## Run order

1. Simulate the firmware in the capstone lesson (MicroSim) until the logic is right.
2. Start Mosquitto (see `../mqtt/README.md`), then `python server/ingest.py`.
3. Flash `firmware/main.py` with Thonny (edit Wi-Fi/broker settings at the top), or run `python ../mqtt/publisher.py` as a stand-in device.
4. `ollama pull qwen2.5:1.5b`, then `python server/assistant.py "How is my basil doing?"`

## Safety

The firmware enforces a 20-second pump limit and a cooldown on the device itself. The assistant can only *read* data; pump commands require explicit confirmation and are re-checked by the firmware.
