/* M.A.X. front-end: chat, history, memory center, settings, diagnostics. */
"use strict";

const $ = (sel) => document.querySelector(sel);
const state = {
  conversationId: null,
  conversations: [],
  settings: null,
  streaming: false,
};

/* ---------------------------------------------------------------- api */

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok && res.status !== 409) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${res.status}`);
  }
  return res.json();
}

/* ------------------------------------------------------------- status */

async function refreshStatus() {
  try {
    const status = await api("/api/status");
    state.settings = status.settings;
    const dot = $("#engine-dot");
    const label = $("#engine-label");
    dot.className = "dot " + (status.engine_online ? "on" : "off");
    label.textContent = status.engine_online
      ? `${status.models.length} model(s) ready`
      : "engine offline — start Ollama";
    fillSettings(status);
    fillDiagnostics(status);
  } catch {
    $("#engine-dot").className = "dot off";
    $("#engine-label").textContent = "server unreachable";
  }
}

/* ------------------------------------------------------- conversations */

async function refreshConversations() {
  state.conversations = await api("/api/conversations");
  const list = $("#conversation-list");
  list.innerHTML = "";
  for (const conv of state.conversations) {
    const item = document.createElement("div");
    item.className = "conv-item" + (conv.id === state.conversationId ? " active" : "");
    item.textContent = conv.title || "(untitled)";
    item.onclick = () => openConversation(conv.id);
    list.appendChild(item);
  }
}

async function openConversation(id) {
  state.conversationId = id;
  const messages = await api(`/api/conversations/${id}/messages`);
  const chat = $("#chat");
  chat.innerHTML = "";
  for (const msg of messages) addMessage(msg.role, msg.content, false);
  const conv = state.conversations.find((c) => c.id === id);
  $("#chat-title").textContent = conv ? conv.title : "Conversation";
  $("#empty-state").hidden = messages.length > 0;
  refreshConversations();
  scrollDown();
}

function addMessage(role, content, streaming = false) {
  $("#empty-state").hidden = true;
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user" : "max"}` + (streaming ? " streaming" : "");
  div.textContent = content;
  $("#chat").appendChild(div);
  scrollDown();
  return div;
}

function scrollDown() {
  const scroller = $("#chat-scroll");
  scroller.scrollTop = scroller.scrollHeight;
}

/* ---------------------------------------------------------------- chat */

async function send() {
  const input = $("#input");
  const text = input.value.trim();
  if (!text || state.streaming) return;
  state.streaming = true;
  $("#send").disabled = true;
  input.value = "";
  autoGrow();
  addMessage("user", text);
  const replyDiv = addMessage("max", "", true);
  let reply = "";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, conversation_id: state.conversationId }),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === "token") {
          reply += event.content;
          replyDiv.textContent = reply;
          scrollDown();
        } else if (event.type === "start") {
          state.conversationId = event.conversation_id;
        } else if (event.type === "done") {
          replyDiv.classList.remove("streaming");
          if (!event.reply) replyDiv.textContent = "(no response)";
        } else if (event.type === "error") {
          replyDiv.classList.remove("streaming");
          replyDiv.textContent = `⚠ ${event.message}`;
        }
      }
    }
  } catch (error) {
    replyDiv.classList.remove("streaming");
    replyDiv.textContent = `⚠ ${error.message}`;
  }
  replyDiv.classList.remove("streaming");
  state.streaming = false;
  $("#send").disabled = false;
  refreshConversations();
  refreshStatus();
}

function autoGrow() {
  const input = $("#input");
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

/* ------------------------------------------------------------- panels */

function openPanel(name) {
  for (const p of document.querySelectorAll(".panel")) p.hidden = true;
  $(`#panel-${name}`).hidden = false;
  if (name === "memory") refreshMemories();
  if (name === "diagnostics") refreshStatus();
}

function closePanels() {
  for (const p of document.querySelectorAll(".panel")) p.hidden = true;
}

/* -------------------------------------------------------------- memory */

async function refreshMemories() {
  const settings = state.settings || (await api("/api/status")).settings;
  $("#memory-toggle").checked = Boolean(settings.memory_enabled);
  const memories = await api("/api/memories");
  const list = $("#memory-list");
  list.innerHTML = "";
  if (!memories.length) {
    list.innerHTML = '<p class="hint">No memories yet. They appear as M.A.X. learns about you.</p>';
    return;
  }
  for (const memory of memories) {
    const item = document.createElement("div");
    item.className = "memory-item";
    const kind = document.createElement("div");
    kind.className = "memory-kind";
    kind.textContent = memory.kind;
    const text = document.createElement("div");
    text.textContent = memory.content;
    const actions = document.createElement("div");
    actions.className = "m-actions";
    const edit = document.createElement("button");
    edit.textContent = "correct";
    edit.onclick = () => {
      const value = prompt("Correct this memory:", memory.content);
      if (value && value.trim())
        api(`/api/memories/${memory.id}`, {
          method: "PATCH",
          body: JSON.stringify({ content: value.trim() }),
        }).then(refreshMemories);
    };
    const del = document.createElement("button");
    del.className = "del";
    del.textContent = "delete";
    del.onclick = () =>
      api(`/api/memories/${memory.id}`, { method: "DELETE" }).then(refreshMemories);
    actions.append(edit, del);
    item.append(kind, text, actions);
    list.appendChild(item);
  }
}

/* ------------------------------------------------------------ settings */

function fillSettings(status) {
  const s = status.settings;
  $("#set-mode").value = s.mode;
  $("#set-temp").value = s.temperature;
  $("#temp-value").textContent = Number(s.temperature).toFixed(1);
  $("#set-hist").value = s.history_limit;
  $("#hist-value").textContent = s.history_limit;
  const select = $("#set-model");
  select.innerHTML = "";
  const models = status.models.length ? status.models : [s.chat_model];
  for (const model of new Set(models)) {
    const opt = document.createElement("option");
    opt.value = model;
    opt.textContent = model;
    if (model === s.chat_model) opt.selected = true;
    select.appendChild(opt);
  }
  $("#chat-model").textContent = s.chat_model;
}

async function saveSetting(patch) {
  state.settings = await api("/api/settings", {
    method: "POST",
    body: JSON.stringify(patch),
  }).then((r) => r.settings);
  refreshStatus();
}

/* --------------------------------------------------------- diagnostics */

function fillDiagnostics(status) {
  const hw = status.hardware;
  const body = $("#diag-body");
  body.innerHTML = "";
  const rows = [
    ["Inference engine", status.engine_online ? "online" : "offline"],
    ["Installed models", status.models.length],
    ["Active model", status.settings.chat_model],
    ["Performance mode", hw.mode],
    ["RAM", hw.ram_gb ? `${hw.ram_gb} GB` : "unknown"],
    ["CPU cores", hw.cpu_cores],
    ["Operating system", `${hw.os} ${hw.os_version.split(".")[0]}`],
    ["Python", hw.python],
    ["Network", "never required for conversation"],
    ["Telemetry", "none — nothing leaves this machine"],
  ];
  const grid = document.createElement("dl");
  grid.className = "diag-grid";
  for (const [key, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = key;
    const dd = document.createElement("dd");
    if (key === "Inference engine") {
      dd.innerHTML = `<span class="badge ${status.engine_online ? "ok" : "off"}">${value}</span>`;
    } else {
      dd.textContent = String(value);
    }
    grid.append(dt, dd);
  }
  body.appendChild(grid);
}

/* --------------------------------------------------------- voice mode */

const voice = {
  open: false,
  timer: null,
  since: 0,
  state: "idle",
};

function setOrbState(s) {
  const orb = $("#orb");
  orb.className = "orb " + s;
  const labels = {
    idle: "Ready",
    starting: "Waking up…",
    listening: "Listening…",
    thinking: "Thinking…",
    speaking: "Speaking…",
  };
  $("#voice-state-label").textContent = labels[s] || s;
}

function addVoiceLine(role, text) {
  const log = $("#voice-transcript");
  const line = document.createElement("div");
  line.className = "v-line " + (role === "user" ? "v-user" : "v-max");
  line.textContent = text;
  log.appendChild(line);
  log.scrollTop = log.scrollHeight;
}

async function pollVoice() {
  try {
    const snap = await api(`/api/voice/state?since=${voice.since}`);
    voice.state = snap.state;
    setOrbState(snap.state);
    $("#voice-level-fill").style.width =
      Math.min(100, (snap.level || 0) / 40) + "%";
    for (const event of snap.events || []) {
      voice.since = Math.max(voice.since, event.seq || 0);
      if (event.type === "user") addVoiceLine("user", event.text);
      else if (event.type === "max") addVoiceLine("max", event.text);
      else if (event.type === "error") {
        $("#voice-error").textContent = "⚠ " + event.message;
      } else if (event.type === "ended") {
        $("#voice-error").textContent = "";
      }
    }
    const active = snap.state !== "idle";
    $("#voice-start").hidden = active;
    $("#voice-mute").hidden = !active;
    $("#voice-end").hidden = !active;
    $("#voice-mute").textContent = snap.muted ? "Unmute mic" : "Mute mic";
    if (snap.error) $("#voice-error").textContent = "⚠ " + snap.error;
  } catch {
    /* server briefly busy; keep polling */
  }
}

function openVoice() {
  voice.open = true;
  voice.since = 0;
  $("#voice-transcript").innerHTML = "";
  $("#voice-error").textContent = "";
  $("#voice-screen").hidden = false;
  setOrbState(voice.state);
  pollVoice();
  voice.timer = setInterval(pollVoice, 350);
}

function closeVoice() {
  voice.open = false;
  if (voice.timer) clearInterval(voice.timer);
  voice.timer = null;
  if (voice.state !== "idle") api("/api/voice/stop", { method: "POST" });
  $("#voice-screen").hidden = true;
}

/* --------------------------------------------------------------- wire */

document.addEventListener("DOMContentLoaded", () => {
  refreshStatus();
  refreshConversations();

  $("#send").onclick = send;
  $("#input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });
  $("#input").addEventListener("input", autoGrow);

  $("#new-chat").onclick = () => {
    state.conversationId = null;
    $("#chat").innerHTML = "";
    $("#chat-title").textContent = "New conversation";
    $("#empty-state").hidden = false;
    refreshConversations();
  };

  $("#search").addEventListener("input", async (e) => {
    const q = e.target.value.trim();
    if (!q) return refreshConversations();
    const results = await api(`/api/search?q=${encodeURIComponent(q)}`);
    const list = $("#conversation-list");
    list.innerHTML = "";
    for (const conv of results) {
      const item = document.createElement("div");
      item.className = "conv-item";
      item.textContent = conv.title || "(untitled)";
      item.onclick = () => openConversation(conv.id);
      list.appendChild(item);
    }
  });

  document.querySelectorAll("[data-panel]").forEach((btn) => {
    btn.onclick = () => openPanel(btn.dataset.panel);
  });
  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.onclick = closePanels;
  });

  $("#memory-toggle").onchange = (e) =>
    saveSetting({ memory_enabled: e.target.checked }).then(refreshMemories);
  $("#memory-add").onclick = async () => {
    const input = $("#memory-input");
    const content = input.value.trim();
    if (!content) return;
    await api("/api/memories", { method: "POST", body: JSON.stringify({ content }) });
    input.value = "";
    refreshMemories();
  };
  $("#memory-wipe").onclick = async () => {
    if (!confirm("Delete ALL long-term memories? This cannot be undone.")) return;
    await api("/api/memories", { method: "DELETE" });
    refreshMemories();
  };

  $("#voice-mode").onclick = openVoice;
  $("#voice-exit").onclick = closeVoice;
  $("#voice-start").onclick = () =>
    api("/api/voice/start", { method: "POST" }).then(pollVoice);
  $("#voice-end").onclick = () =>
    api("/api/voice/stop", { method: "POST" }).then(pollVoice);
  $("#voice-mute").onclick = () =>
    api("/api/voice/mute", {
      method: "POST",
      body: JSON.stringify({ muted: $("#voice-mute").textContent.startsWith("Mute") }),
    }).then(pollVoice);

  $("#set-mode").onchange = (e) => saveSetting({ mode: e.target.value });
  $("#set-model").onchange = (e) => saveSetting({ chat_model: e.target.value });
  $("#set-temp").oninput = (e) => {
    $("#temp-value").textContent = Number(e.target.value).toFixed(1);
  };
  $("#set-temp").onchange = (e) => saveSetting({ temperature: Number(e.target.value) });
  $("#set-hist").oninput = (e) => {
    $("#hist-value").textContent = e.target.value;
  };
  $("#set-hist").onchange = (e) => saveSetting({ history_limit: Number(e.target.value) });
});
