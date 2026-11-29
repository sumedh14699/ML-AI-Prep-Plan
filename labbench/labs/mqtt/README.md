# MQTT lab

1. Install Mosquitto from mosquitto.org (Windows installer), or run it in Docker:
   `docker run -p 1883:1883 -v ${PWD}/mosquitto.conf:/mosquitto/config/mosquitto.conf eclipse-mosquitto`
2. Create a password file: `mosquitto_passwd -c passwords.txt labbench` and point `mosquitto.conf` at it.
3. Start the broker: `mosquitto -c mosquitto.conf -v`
4. In one terminal: `python subscriber.py`
5. In another: `python publisher.py`

To let an ESP32 on your Wi-Fi connect, the broker must listen on your LAN IP (see `mosquitto.conf`) and Windows Firewall must allow port 1883 on private networks only.
