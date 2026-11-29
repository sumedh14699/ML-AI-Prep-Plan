import { useEffect, useState } from "react";

export const OLLAMA = "http://127.0.0.1:11434";

export interface ChatMsg {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_calls?: { function: { name: string; arguments: Record<string, unknown> } }[];
}

/** Detects a local Ollama server and lists installed models. */
export function useOllama() {
  const [state, setState] = useState<{ status: "checking" | "ok" | "off"; models: string[] }>({ status: "checking", models: [] });
  const check = async () => {
    try {
      const r = await fetch(OLLAMA + "/api/tags", { signal: AbortSignal.timeout(2500) });
      const j = await r.json();
      // Smallest models first, so labs default to the fastest one installed.
      const ms: { name: string; size?: number }[] = j.models ?? [];
      setState({ status: "ok", models: ms.sort((a, b) => (a.size ?? 0) - (b.size ?? 0)).map((m) => m.name) });
    } catch {
      setState({ status: "off", models: [] });
    }
  };
  useEffect(() => {
    check();
  }, []);
  return { ...state, recheck: check };
}

/** Streams a chat completion; calls onToken for each piece. Returns final stats. */
export async function chatStream(
  model: string,
  messages: ChatMsg[],
  options: Record<string, number>,
  onToken: (t: string) => void,
  signal?: AbortSignal,
) {
  const r = await fetch(OLLAMA + "/api/chat", {
    method: "POST",
    body: JSON.stringify({ model, messages, stream: true, options }),
    signal,
  });
  if (!r.ok || !r.body) throw new Error(`Ollama returned ${r.status}: ${await r.text()}`);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let stats: { eval_count?: number; eval_duration?: number; prompt_eval_count?: number } = {};
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    for (const l of lines) {
      if (!l.trim()) continue;
      const j = JSON.parse(l);
      if (j.message?.content) onToken(j.message.content);
      if (j.done) stats = j;
    }
  }
  return stats;
}

export async function chatOnce(model: string, messages: ChatMsg[], extra: Record<string, unknown> = {}) {
  const r = await fetch(OLLAMA + "/api/chat", { method: "POST", body: JSON.stringify({ model, messages, stream: false, ...extra }) });
  if (!r.ok) throw new Error(`Ollama returned ${r.status}: ${await r.text()}`);
  return (await r.json()).message as ChatMsg;
}

export async function embed(model: string, input: string[]): Promise<number[][]> {
  const r = await fetch(OLLAMA + "/api/embed", { method: "POST", body: JSON.stringify({ model, input }) });
  if (!r.ok) throw new Error(`Embedding failed (${r.status}). Try: ollama pull ${model}`);
  return (await r.json()).embeddings;
}

/** Safe arithmetic evaluator for the agent's calculator tool (no eval). */
export function calc(expr: string): number {
  const s = expr.replace(/\s+/g, "");
  let i = 0;
  const peek = () => s[i];
  const num = (): number => {
    if (peek() === "(") {
      i++;
      const v = add();
      if (s[i++] !== ")") throw new Error("missing )");
      return v;
    }
    if (peek() === "-") {
      i++;
      return -num();
    }
    const m = s.slice(i).match(/^\d+(\.\d+)?/);
    if (!m) throw new Error(`unexpected "${peek() ?? "end"}"`);
    i += m[0].length;
    return parseFloat(m[0]);
  };
  const pow = (): number => {
    const b = num();
    if (peek() === "^") {
      i++;
      return b ** pow();
    }
    return b;
  };
  const mul = (): number => {
    let v = pow();
    while (peek() === "*" || peek() === "/" || peek() === "%") {
      const op = s[i++];
      const r = pow();
      v = op === "*" ? v * r : op === "/" ? v / r : v % r;
    }
    return v;
  };
  const add = (): number => {
    let v = mul();
    while (peek() === "+" || peek() === "-") {
      const op = s[i++];
      const r = mul();
      v = op === "+" ? v + r : v - r;
    }
    return v;
  };
  const v = add();
  if (i < s.length) throw new Error(`unexpected "${s[i]}"`);
  return v;
}
