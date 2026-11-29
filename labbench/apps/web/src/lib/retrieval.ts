/** Tiny in-browser retrieval: chunking + TF-IDF + cosine similarity. Good enough to see how RAG works. */
const STOP = new Set(
  "a an the and or of to in on for is are was were be been it its this that with as at by from what which who how why when do does did can not no".split(
    " ",
  ),
);

export const tokenize = (t: string) =>
  t
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w && !STOP.has(w))
    .map((w) => (w.length > 4 && w.endsWith("s") ? w.slice(0, -1) : w));

export interface Chunk {
  id: number;
  doc: string;
  text: string;
}

export function chunkDocs(docs: { title: string; text: string }[], size: number, overlap: number): Chunk[] {
  const out: Chunk[] = [];
  const step = Math.max(1, size - overlap);
  for (const d of docs) {
    const words = d.text.split(/\s+/).filter(Boolean);
    for (let i = 0; i < words.length; i += step) {
      out.push({ id: out.length, doc: d.title, text: words.slice(i, i + size).join(" ") });
      if (i + size >= words.length) break;
    }
  }
  return out;
}

export function buildIndex(chunks: Chunk[]) {
  const df = new Map<string, number>();
  const tfs = chunks.map((c) => {
    const tf = new Map<string, number>();
    for (const w of tokenize(c.text)) tf.set(w, (tf.get(w) ?? 0) + 1);
    for (const w of tf.keys()) df.set(w, (df.get(w) ?? 0) + 1);
    return tf;
  });
  const N = chunks.length;
  const idf = (w: string) => Math.log((N + 1) / ((df.get(w) ?? 0) + 1)) + 1;
  const vec = (tf: Map<string, number>) => {
    const v = new Map<string, number>();
    let norm = 0;
    for (const [w, c] of tf) {
      const x = (1 + Math.log(c)) * idf(w);
      v.set(w, x);
      norm += x * x;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [w, x] of v) v.set(w, x / norm);
    return v;
  };
  const vecs = tfs.map(vec);
  return {
    search(q: string, k: number) {
      const tf = new Map<string, number>();
      for (const w of tokenize(q)) tf.set(w, (tf.get(w) ?? 0) + 1);
      const qv = vec(tf);
      return vecs
        .map((v, i) => {
          let s = 0;
          for (const [w, x] of qv) s += x * (v.get(w) ?? 0);
          return { chunk: chunks[i], score: s, matched: [...qv.keys()].filter((w) => v.has(w)) };
        })
        .sort((a, b) => b.score - a.score)
        .slice(0, k);
    },
  };
}

export const SAMPLE_DOCS = [
  {
    title: "Plant care guide",
    text: "Basil needs six to eight hours of sunlight each day. Water basil when the top two centimeters of soil feel dry. Overwatering causes yellow leaves and root rot. Keep basil between 18 and 30 degrees Celsius. Pinch off flowers to keep the leaves tasty. Ferns prefer indirect light and humid air. Mist ferns daily or place them on a tray of wet pebbles. Succulents store water in their leaves, so water them only every two to three weeks. Soil moisture sensors read between 0 and 1023 on a 10 bit ADC; dry soil reads high and wet soil reads low on most capacitive sensors.",
  },
  {
    title: "Greenhouse device manual",
    text: "The greenhouse controller is an ESP32 board. It publishes sensor readings to the MQTT topic greenhouse slash zone1 slash telemetry every 30 seconds. Temperature comes from a DHT22 sensor on GPIO 4. Soil moisture is read on ADC pin 34. The water pump is driven by a relay on GPIO 26; never run the pump for more than 20 seconds at a time. To reset the controller, hold the BOOT button for five seconds. Firmware updates are delivered over the air and the device keeps two partitions so it can roll back if an update fails. The battery lasts about nine days when the device sleeps between readings.",
  },
  {
    title: "Support FAQ",
    text: "If the dashboard shows no data, check that the controller is connected to Wi-Fi and that the MQTT broker address is correct. A red LED blinking twice means the sensor was not found. A red LED blinking three times means the Wi-Fi password is wrong. Warranty covers manufacturing defects for one year but does not cover water damage. Replacement pumps cost 12 dollars. Contact support by email; responses usually arrive within two working days.",
  },
];
