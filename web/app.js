// Connects to the server and updates the page.
import { CallAudio } from "./audio.js";

const $ = (id) => document.getElementById(id);
const STATUS = {
  stopped: "Not connected", ending: "Ending call", ended: "Call ended", connecting: "Connecting", disconnected: "Disconnected",
  listening: "Listening", thinking: "Thinking", speaking: "Speaking",
};
const RETRY_MS = 2000, GIVE_UP_MS = 180000;
let call = null; // the current call: { audio, ws }

// ---- Small helpers ----

function element(tag, className, text = "") {
  const e = document.createElement(tag);
  e.className = className;
  e.textContent = text; // textContent, not innerHTML: speech can never run as code
  return e;
}

function setStatus(state) {
  $("status").dataset.state = state;
  $("status").textContent = STATUS[state] || state;
}

function notice(text, button = "") {
  $("notice-text").textContent = text;
  $("reconnect").textContent = button;
  $("reconnect").hidden = !button;
  $("notice").hidden = !text;
}

// ---- Conversation ----

function addToChat(node) {
  const box = $("transcript");
  box.querySelector(".empty")?.remove();
  box.append(node);
  box.scrollTop = box.scrollHeight;
}

const clearPartial = () => document.querySelector(".partial")?.remove();

function showPartial(text) {
  clearPartial();
  addToChat(element("p", "bubble user partial", text));
}

function showMessage(role, text) {
  if (role === "user") clearPartial();
  const last = $("transcript").lastElementChild;
  if (role === "bot" && last?.classList.contains("bot")) { // same reply, next sentence
    last.textContent += " " + text.trim();
    $("transcript").scrollTop = $("transcript").scrollHeight;
  } else {
    addToChat(element("p", `bubble ${role}`, text));
  }
}

// ---- Side panels ----

function showToolCall(msg) {
  const item = element("li", "");
  item.dataset.call = msg.id;
  item.append(element("p", "name", msg.name), element("p", "detail", msg.summary));
  $("activity").querySelector(".empty")?.remove();
  $("activity").prepend(item); // newest first
}

function showToolResult(msg) {
  const item = [...$("activity").children].find((li) => li.dataset.call === msg.id);
  item?.append(element("p", msg.ok ? "good" : "warn", `${msg.status.replaceAll("_", " ")}: ${msg.summary}`));
  if (msg.status === "booked") loadBookings();
}

async function loadBookings() {
  try {
    const response = await fetch("/api/bookings");
    if (!response.ok) return;
    const items = (await response.json()).map((b) => {
      const when = new Date(`${b.date}T${b.slot}`).toLocaleString("en-IN", {
        weekday: "short", day: "numeric", month: "short", hour: "numeric", minute: "2-digit",
      });
      const kind = b.kind === "test_drive" ? "Test drive" : "Service";
      const item = element("li", "");
      item.append(
        element("p", "name", `${kind}: ${b.item}`),
        element("p", "", when),
        element("p", "detail", `${b.dealer}, ${b.city}`),
        element("p", "detail", `${b.name}, ${b.phone}, ID ${b.booking_id}`),
      );
      return item;
    });
    if (items.length) $("bookings").replaceChildren(...items);
  } catch { /* offline: keep showing the old list */ }
}

// ---- Messages from the server ----

const HANDLERS = {
  waking: () => {}, // accepted, but still loading
  ready: () => begin(call),
  busy: (m) => { end("stopped"); notice(m.text, "Try again"); },
  interrupt: () => call.audio.stopPlayback(),
  // The goodbyes have begun: stop listening for good, but let the farewell play.
  ending: () => {
    call.ending = true;
    clearPartial();
    setStatus("ending");
  },
  status: (m) => {
    if (call.ending) return;
    if (m.value !== "thinking") clearPartial(); // it was only a noise
    setStatus(m.value);
  },
  partial: (m) => { if (!call.ending) showPartial(m.text); },
  transcript: (m) => {
    if (m.role === "user") $("provider").textContent = $("latency").textContent = "–"; // new turn
    showMessage(m.role, m.text);
  },
  tool_call: showToolCall,
  tool_result: showToolResult,
  provider: (m) => {
    $("provider").textContent = m.name[0].toUpperCase() + m.name.slice(1);
    $("provider").title = m.model;
  },
  latency: (m) => { $("latency").textContent = `${(m.ms / 1000).toFixed(1)} s`; },
  error: (m) => {
    if (call) call.lastError = m.text;
    addToChat(element("p", "system", m.text));
  },
};

// ---- Starting and ending a call ----

async function start() {
  notice("");
  const c = (call = { audio: new CallAudio() });
  setStatus("connecting");
  showButton(true);
  try {
    await c.audio.openMic();
  } catch (error) {
    if (call === c) { end("stopped"); notice(micProblem(error)); }
    return;
  }
  if (call !== c) return; // the user pressed stop while we waited

  c.giveUpAt = Date.now() + GIVE_UP_MS;
  c.slow = setTimeout(() => notice("Waking up the server, this can take up to a minute."), 2000);
  connect(c);
}

// A sleeping server refuses connections until it's awake, so keep trying.
function connect(c) {
  if (call !== c) return;
  c.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  c.ws.binaryType = "arraybuffer";
  c.ws.onmessage = (event) => {
    if (call !== c) return;
    if (event.data instanceof ArrayBuffer) return c.audio.play(event.data);
    const msg = JSON.parse(event.data);
    HANDLERS[msg.type]?.(msg);
  };
  c.ws.onclose = () => {
    if (call !== c) return;
    if (!c.ready && !c.lastError) {
      if (Date.now() < c.giveUpAt) return setTimeout(() => connect(c), RETRY_MS);
      c.lastError = "The server is not responding.";
    }
    if (!c.ending) return dropped();
    // A normal goodbye. Wait for the last words, then switch the mic off.
    setTimeout(() => { if (call === c) end("ended"); }, c.audio.secondsLeft() * 1000);
  };
}

// The server is ready for us to talk.
function begin(c) {
  c.ready = true;
  clearTimeout(c.slow);
  notice("");
  c.audio.startMic((chunk) => { if (c.ws.readyState === WebSocket.OPEN && !c.ending) c.ws.send(chunk); })
    .catch((error) => { if (call === c) { end("stopped"); notice(micProblem(error)); } });
  setStatus("listening");
  if ($("transcript").querySelector(".bubble")) addToChat(element("p", "system", "New conversation"));
  animate(c);
}

function end(state) {
  const c = call;
  call = null; // first, so that closing the socket isn't mistaken for a drop
  clearTimeout(c?.slow);
  if (c && !c.ready) notice(""); // remove "waking up"
  c?.ws?.close();
  c?.audio.close();
  clearPartial();
  $("mic-wrap").style.setProperty("--level", 0);
  setStatus(state);
  showButton(false);
  if (state === "ended") $("hint").textContent = "Tap to start a new call";
}

function dropped() {
  const reason = call.lastError || "The connection was lost.";
  end("disconnected");
  notice(`${reason} Reconnecting starts a new conversation.`, "Reconnect");
}

function showButton(on) {
  $("mic").classList.toggle("on", on);
  $("mic").setAttribute("aria-label", on ? "Stop talking" : "Start talking");
  $("hint").textContent = on ? "Tap to stop" : "Tap to start";
}

function animate(c) {
  if (call !== c) return;
  $("mic-wrap").style.setProperty("--level", c.audio.level().toFixed(2));
  requestAnimationFrame(() => animate(c));
}

// ---- When things go wrong ----

function micProblem(error) {
  switch (error.name) {
    case "NotAllowedError": return "Microphone access is blocked. Please allow it in your browser's site settings, then tap the mic again.";
    case "NotFoundError": return "No microphone was found. Please connect one and try again.";
    case "NotReadableError": return "Your microphone could not be used. Another app may be using it.";
    default: return `The microphone could not start: ${error.message}`;
  }
}

function browserProblem() {
  if (!window.isSecureContext) return "Browsers only allow the microphone on a secure page. Please use an https:// address, or localhost on this computer.";
  if (!window.WebSocket || !window.AudioContext || !window.AudioWorkletNode || !navigator.mediaDevices?.getUserMedia) {
    return "Sorry, this browser is not supported. Please use a recent version of Chrome, Edge, Firefox or Safari.";
  }
  return "";
}

window.addEventListener("offline", () => {
  if (call && !["localhost", "127.0.0.1"].includes(location.hostname)) dropped();
});
document.addEventListener("visibilitychange", () => { if (!document.hidden) call?.audio.wake(); });

$("mic").onclick = () => (call ? end("stopped") : start());
$("reconnect").onclick = () => { if (!call) start(); };

const problem = browserProblem();
if (problem) { notice(problem); $("mic").disabled = true; }
loadBookings();
