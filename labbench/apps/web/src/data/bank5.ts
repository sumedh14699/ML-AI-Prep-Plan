import { bug, mcq, num, order, tf, type Bank } from "./bankTypes";

export const B5: Bank = {
  "materials-semiconductors": [
    num("A band gap of 1.24 eV emits photons of what wavelength in nm (λ ≈ 1240/E)?", 1000, "1240 / 1.24 = 1000 nm (infrared)."),
    mcq("Boron doping makes silicon…", ["P-type, adding holes", "N-type, adding free electrons", "An insulator", "A metal"], 0, "Boron has one fewer outer electron."),
    tf("True or false?", [["Insulators have a large band gap.", true], ["Heat increases free carriers in a semiconductor.", true], ["A diode conducts equally in both directions.", false]]),
  ],
  "ohms-law": [
    num("12 V across 480 Ω. Current in mA?", 25, "12 / 480 = 0.025 A = 25 mA.", { unit: "mA" }),
    num("A 100 Ω resistor carries 0.2 A. Power in watts?", 4, "P = I²R = 0.04 × 100 = 4 W."),
    tf("True or false?", [["Double the voltage across a fixed resistor, double the current.", true], ["A quarter-watt resistor is fine at 1 W.", false], ["Current flows only in a closed loop.", true]]),
  ],
  circuits: [
    num("R1 = 1 kΩ and R2 = 3 kΩ in series from 8 V. Voltage across R2?", 6, "8 × 3k/4k = 6 V.", { unit: "V" }),
    num("Two resistors 60 Ω and 30 Ω in parallel. Total resistance?", 20, "(60×30)/(60+30) = 20 Ω.", { unit: "Ω" }),
    tf("True or false?", [["Series circuits share the same current.", true], ["Parallel branches share the same voltage.", true], ["A voltage divider can power a heavy load.", false]]),
  ],
  components: [
    num("5 V supply, red LED 2 V, target 10 mA. Resistor in ohms?", 300, "(5 − 2) / 0.01 = 300 Ω.", { unit: "Ω" }),
    num("RC circuit with R = 10 kΩ and C = 100 µF. τ = RC in seconds?", 1, "10,000 × 0.0001 = 1 s."),
    mcq("A flyback diode across a relay coil…", ["Absorbs the voltage spike when switched off", "Makes the relay switch faster", "Lights up the coil", "Reverses the current"], 0, "Inductive kickback protection."),
    tf("True or false?", [["Decoupling capacitors sit next to chip power pins.", true], ["An LED needs no current limiting.", false], ["A logic-level MOSFET gate draws almost no steady current.", true]]),
  ],
  "safety-tools": [
    mcq("To measure current you place the meter…", ["In series", "Across the supply", "Across the LED", "On the table"], 0, "Break the loop and insert it."),
    tf("True or false?", [["Measure resistance with the circuit powered.", false], ["Lithium cells need a protection circuit and proper charger.", true], ["Beginners should avoid mains wiring.", true]]),
    order("Order a safe first power-up.", ["Check wiring against the schematic", "Measure the supply with a multimeter", "Connect the microcontroller", "Power on and test one function at a time"], "Verify before connecting."),
  ],
  "digital-logic-adc-pwm": [
    num("A 12-bit ADC with 3.3 V reference reads 2048. Voltage?", 1.65, "2048/4095 × 3.3 ≈ 1.65 V.", { tol: 0.02 }),
    num("PWM at 25% duty on a 3.3 V pin: average voltage?", 0.825, "0.25 × 3.3.", { tol: 0.01 }),
    tf("True or false?", [["NAND gates can build every other gate.", true], ["Sampling below twice the signal frequency causes aliasing.", true], ["PWM below ~60 Hz is smooth to the eye.", false]]),
  ],
  sensors: [
    mcq("An NTC thermistor's resistance as it warms…", ["Falls", "Rises", "Stays constant", "Becomes infinite"], 0, "Negative temperature coefficient."),
    tf("True or false?", [["Digital sensors usually calibrate internally.", true], ["The speed of sound depends on air temperature.", true], ["A DHT22 can be read every 10 ms.", false, "About every 2 s."]]),
    num("An echo takes 5.8 ms round trip. Distance at 343 m/s, in cm?", 99.5, "343 × 0.0058 / 2 ≈ 0.995 m.", { tol: 2, unit: "cm" }),
  ],
  "signal-conditioning": [
    mcq("Occasional spikes call for…", ["A median filter", "A bigger window average", "No filter", "Higher gain"], 0, "Medians ignore outliers."),
    num("EMA with α = 0.2, previous 10, new reading 20. New output?", 12, "0.2×20 + 0.8×10 = 12."),
    tf("True or false?", [["Calibration fixes offset and gain errors.", true], ["Larger smoothing windows add delay.", true], ["Averaging n readings cuts random noise by n.", false, "By √n."]]),
  ],
  actuators: [
    mcq("A hobby servo's angle is set by…", ["Pulse width", "Supply voltage", "Pin colour", "Current only"], 0, "About 0.5–2.5 ms pulses every 20 ms."),
    tf("True or false?", [["Steppers move a fixed angle per step.", true], ["GPIO pins can drive a motor directly.", false], ["Pumps need a software run-time limit.", true]]),
    order("Order the chain to run a pump.", ["GPIO signal", "Driver (MOSFET/relay)", "Separate power supply", "Pump with flyback diode"], "Control, switch, power, load."),
  ],
  "mcu-gpio": [
    mcq("An unconnected input pin without a pull resistor…", ["Floats and reads random values", "Reads a solid 0", "Reads a solid 1", "Burns out the pin"], 0, "Use a pull-up or pull-down."),
    bug("The button should toggle an LED. Which line is wrong?", ["button = Pin(14, Pin.IN)", "led = Pin(2, Pin.OUT)", "if button.value() == 0:", "    led.toggle()"], 0, "No pull-up configured: pass Pin.PULL_UP so the pin has a defined level."),
    tf("True or false?", [["An ESP32 has milliwatts-level sleep power.", true], ["A microcontroller usually runs a full desktop OS.", false], ["GPIO logic on the ESP32 is 3.3 V.", true]]),
  ],
  "interrupts-timers": [
    mcq("Keep an interrupt handler…", ["Short, setting a flag", "Long, doing the Wi-Fi work inside", "Sleeping until it finishes", "Printing a lot of debug text"], 0, "Heavy work belongs in the main loop."),
    tf("True or false?", [["Debouncing ignores edges right after the first.", true], ["Polling can miss a very short press.", true], ["An ISR is a good place to upload data.", false]]),
    num("A button bounces for 8 ms. A 50 ms lock-out starts at the first edge. How many presses are counted?", 1, "The bounce edges fall inside the lock-out."),
  ],
  buses: [
    mcq("I2C devices on one bus are distinguished by…", ["Address", "Wire colour", "Voltage", "Speed"], 0, "Seven-bit addresses."),
    tf("True or false?", [["SPI uses a chip-select per device.", true], ["UART needs a shared clock wire.", false], ["I2C needs pull-up resistors.", true]]),
    num("UART at 9600 baud sends a byte with 1 start, 8 data, 1 stop bit. Bits on the wire per byte?", 10, "1 + 8 + 1 = 10."),
  ],
  "low-power": [
    num("Average 2 mA on a 2000 mAh battery (80% usable). Days of life?", 33.3, "1600 / 2 = 800 h = 33.3 days.", { tol: 1 }),
    mcq("Which saves the most energy?", ["Waking less often", "A faster CPU clock", "Brighter indicator LEDs", "More sensors on the board"], 0, "Duty cycle dominates."),
    tf("True or false?", [["Deep sleep keeps normal RAM contents.", false], ["Radio-on time is usually the biggest cost.", true], ["Dev boards often draw far more asleep than the bare chip.", true]]),
  ],
  rtos: [
    mcq("Rate-monotonic scheduling gives highest priority to…", ["The shortest period", "The longest-running task", "The newest task", "A randomly chosen task"], 0, "Tightest deadlines first."),
    num("Tasks use 2/10, 5/20 and 12/50. Total CPU utilisation in percent?", 69, "0.2 + 0.25 + 0.24 = 0.69.", { unit: "%", tol: 1 }),
    tf("True or false?", [["Mutexes protect shared resources.", true], ["Preemption lets a high-priority task interrupt a lower one.", true], ["Utilisation above 100% can still meet all deadlines.", false]]),
  ],
  "networking-basics": [
    mcq("A TCP port identifies…", ["The program receiving the data", "The device itself", "The cable it travels on", "The router in between"], 0, "IP finds the machine, port finds the service."),
    num("11 bytes of payload in a packet with 40 bytes of TCP/IP headers. Payload share in percent?", 21.6, "11/51 ≈ 21.6%.", { tol: 1, unit: "%" }),
    tf("True or false?", [["TCP retransmits lost packets.", true], ["UDP guarantees delivery.", false], ["Batching readings reduces header overhead per reading.", true]]),
  ],
  wireless: [
    mcq("Best radio for a battery sensor 5 km away sending tiny packets?", ["LoRa", "Wi-Fi", "Bluetooth Classic", "Ethernet"], 0, "Long range, low power."),
    tf("True or false?", [["Mesh networks route through mains-powered devices.", true], ["Wi-Fi is the lowest-power option.", false], ["Higher LoRa spreading factor increases range and airtime.", true]]),
    order("Order these by typical data rate, fastest first.", ["Wi-Fi", "Bluetooth LE", "Zigbee", "LoRa"], "Roughly tens of Mbit/s, ~1 Mbit/s, 250 kbit/s, then a few kbit/s."),
  ],
  mqtt: [
    mcq("The wildcard that matches exactly one level is…", ["+", "#", "*", "?"], 0, "# matches all remaining levels."),
    mcq("Which QoS may deliver a message twice?", ["QoS 1", "QoS 0", "QoS 2", "None"], 0, "At least once."),
    tf("True or false?", [["A retained message is delivered to new subscribers.", true], ["Publishers connect directly to subscribers.", false], ["Last will announces unexpected disconnects.", true]]),
  ],
  "protocols-http-coap": [
    mcq("Pushing live updates to a browser dashboard fits…", ["WebSockets or MQTT over WebSockets", "Plain HTTP polling every 100 ms", "UART", "SPI"], 0, "Server push avoids wasteful polling."),
    tf("True or false?", [["CoAP is HTTP-like over UDP.", true], ["MQTT lets a device behind NAT receive commands.", true], ["HTTP headers are tiny.", false]]),
    num("50 browsers poll every 100 ms. Requests per second?", 500, "50 × 10 = 500."),
  ],
  "iot-architecture": [
    order("Order the data flow.", ["Device reads sensors", "Gateway or broker receives", "Processing and storage", "Dashboard or action"], "Sense, move, process, present."),
    tf("True or false?", [["Give messages sequence numbers to detect gaps.", true], ["Safety limits can live only in the cloud.", false], ["Store-and-forward buffers survive outages.", true]]),
    mcq("A command is delivered twice. The system should be…", ["Idempotent", "Fragile", "Faster", "Offline"], 0, "Repeats must be harmless."),
  ],
  "iot-data-dashboards": [
    mcq("Why store min and max when downsampling?", ["Averages hide spikes", "To save disk space", "For nicer colours on charts", "Databases require it"], 0, "Short events can vanish."),
    tf("True or false?", [["Hysteresis reduces alert flapping.", true], ["Alerts should say what to do.", true], ["Raw data should be kept forever at full rate.", false]]),
    num("Readings every 10 s for 24 h, downsampled to 5-minute buckets. Rows per day?", 288, "24 × 12 = 288."),
  ],
  "node-red-flows": [
    mcq("What travels between Node-RED nodes?", ["A msg object", "Electricity", "Threads", "Files only"], 0, "msg.payload and friends."),
    tf("True or false?", [["Add a rate limit before actuator outputs.", true], ["Visual flows are best for very complex logic.", false], ["Node-RED can subscribe to MQTT topics.", true]]),
    order("Order a greenhouse flow.", ["MQTT in", "Parse and convert", "Switch on soil < 30", "Rate-limited pump command"], "Receive, convert, decide, act safely."),
  ],
  "ota-provisioning": [
    mcq("Rollback after a bad update is possible because…", ["A known-good partition is kept", "The update is deleted after install", "Users revert it by hand", "Wi-Fi saves a copy"], 0, "A/B partitions."),
    tf("True or false?", [["Roll out to a small canary group first.", true], ["One shared password for the fleet is fine.", false], ["Signed firmware protects against impersonated updates.", true]]),
    num("Fleet of 2,000 with a 1% canary. Devices in the first stage?", 20, "2000 × 0.01 = 20."),
  ],
  "tinyml-workflow": [
    mcq("Why use int8 on a microcontroller?", ["4× smaller and integer maths", "More accuracy, always", "It allows larger models", "It adds Wi-Fi support"], 0, "Memory and speed."),
    tf("True or false?", [["Use identical feature code on the PC and the device.", true], ["Transmitting raw data is the cheapest in energy.", false], ["Accuracy should be measured on the device.", true]]),
    num("56 int8 weights occupy how many bytes?", 56, "One byte each."),
  ],
  "sensor-anomaly": [
    mcq("Why use frequency-band features for vibration?", ["Faults appear at set frequencies", "They are cheaper to compute", "They remove noise completely", "They need no sampling"], 0, "Spectral signatures."),
    tf("True or false?", [["Persistence (N windows in a row) reduces false alarms.", true], ["Lower thresholds usually reduce false alarms.", false], ["Baselines should be learned from healthy data.", true]]),
    num("Healthy RMS mean 1.0, std 0.1. A window RMS of 1.5 is how many standard deviations above the mean?", 5, "(1.5 − 1.0) / 0.1 = 5."),
  ],
  "edge-vs-cloud": [
    mcq("A camera that must work offline and keep video private fits…", ["Edge inference", "Cloud only", "No inference", "Manual review"], 0, "Data stays on the device."),
    num("Sending 32 kB/s for an hour in MB?", 115.2, "32 × 3600 / 1000 = 115.2 MB.", { tol: 2 }),
    tf("True or false?", [["Edge inference can cut radio energy.", true], ["Hybrid designs send only events to the cloud.", true], ["Large LLMs fit on an ESP32.", false]]),
  ],
  "iot-security": [
    mcq("Per-device credentials mean a stolen device…", ["Compromises only itself", "Compromises all devices", "Is harmless always", "Can't connect"], 0, "Revoke one."),
    tf("True or false?", [["TLS needs certificate checking on the device.", true], ["Open MQTT brokers on the internet are a real problem.", true], ["Default shared passwords are acceptable.", false]]),
    order("Order secure provisioning.", ["Generate unique credentials", "Flash them securely", "Register the device", "Disable debug ports"], "Identity first, then lock down."),
  ],
  "power-budget": [
    num("0.2 mA average on a 1000 mAh battery (80% usable): days?", 166.7, "800 / 0.2 = 4000 h ≈ 166.7 days.", { tol: 3 }),
    mcq("Solar panels should be sized for…", ["The worst month", "The summer peak", "The average", "Noon only"], 0, "Winter has the fewest sun hours."),
    num("Device uses 120 mWh/day, panel gets 2 sun-hours at 70% efficiency. Minimum panel watts?", 0.0857, "0.12 / (2×0.7) = 0.086 W.", { tol: 0.01 }),
  ],
  "pcb-design": [
    mcq("Where should the ESP32 antenna area have no copper?", ["Under and around the antenna", "Under the USB port", "Everywhere on the board", "Nowhere"], 0, "Copper detunes the antenna."),
    tf("True or false?", [["Run DRC before ordering boards.", true], ["Thin signal traces suit 2 A loads.", false], ["Test points on power rails help debugging.", true]]),
    order("Order the PCB workflow.", ["Schematic", "Footprints", "Layout and routing", "DRC then Gerbers"], "Design, check, export."),
  ],
  "bom-scaling": [
    num("One-off costs of USD 6,000, unit margin USD 24. Break-even units?", 250, "6000 / 24 = 250."),
    mcq("Why pick multi-sourced parts?", ["Avoid redesign if a part is discontinued", "They look prettier", "They need no testing", "They are lighter"], 0, "Supply risk."),
    tf("True or false?", [["Cost per unit usually falls with volume.", true], ["Certification is often a large one-off cost.", true], ["Prototype cost equals production cost.", false]]),
  ],
  "iot-blueprints": [
    mcq("A common pattern for bandwidth and privacy is…", ["Process at the edge, send features or events", "Send all the raw data", "Avoid using sensors", "Use only cables"], 0, "Edge processing scales."),
    tf("True or false?", [["Low-cost air sensors need calibration.", true], ["Blueprints work unchanged in any environment.", false], ["Each application should define what runs on the device.", true]]),
    order("Order the generic IoT skeleton.", ["Sense", "Process at the edge", "Communicate", "Store, analyse and act"], "Sense to act."),
  ],
};
