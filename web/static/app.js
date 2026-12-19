/* HELIOS web client.
 *
 * No framework, no build step: one store, a pure render function per panel, one
 * subscription to /events. Served by the same FastAPI app that answers, so every fetch
 * here is same-origin and the service needs no CORS header at all.
 *
 * The contract it depends on, from web/app.py:
 *   GET  /stats                 documents, chunks, model, uptime_seconds, clients,
 *                               model_slots_free, events_dropped, followup_open, ...
 *   POST /ask                   {q, channel} -> {text, intent, query, hits, sources, grounded}
 *   POST /ask/stream            same body -> SSE frames; final frame `done` carries the answer
 *   GET  /corpus                {files: [{source, chunks, pages, indexed}], stats, papers_dir}
 *   POST /upload                multipart `file` -> {source, chunks, replaced, stats}
 *   DELETE /corpus/{name}?confirm=true
 *   POST /reindex               -> {indexed, stats}
 *   GET  /history?limit=N       {items: [{id, asked, at, intent, channel, text, sources, hits, grounded}]}
 *   DELETE /history?confirm=true
 *   POST /tts                   {text} -> audio/mpeg bytes
 *   POST /voice?channel=&require_wake=   multipart `file` (16 kHz mono 16-bit WAV)
 *                               -> {woke, reason, transcript, query, followup_open, answer}
 *   WS   /events                {seq, event, data, at}; `heartbeat` only, plus `pong` with no data
 *
 * State comes from two places and they are not the same thing. `state` frames describe
 * the service as a whole -- one shared picture, so a question from the desktop overlay
 * arrives here too. The pill this page paints for its *own* request is separate, for the
 * same reason main.py needed own_state(): while this browser is asking, the pill belongs
 * to this browser. See claimState / releaseClaim below.
 */

const MAX_QUERY_CHARS = 500;      // web/app.py MAX_QUERY_CHARS
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const MAX_WAV_BYTES = 2 * 1024 * 1024;   // web/app.py MAX_WAV_BYTES: ~60 s at 16 kHz mono 16-bit
const HISTORY_LIMIT = 25;
const BAR_COUNT = 16;

// ---------------------------------------------------------------------- store
// The only place state lives. Panels read it; nothing else paints anything directly.
const state = {
  connected: false,
  state: "OFFLINE",
  claim: null,            // a state this page is *doing*, which frames must not overrule
  stats: null,
  files: [],
  papersDir: null,
  history: [],
  activity: [],
  hits: 0,
  topSource: null,        // bus frame `source`: the file the passages came from
  followupOpen: 0,
  messages: [],           // {kind: "you"|"answer", text, query, hits, sources, grounded, id}
  pending: null,          // the ask in flight: {query, step, element}
  recording: null,        // the mic clip in flight: {startedAt}, or null
  passage: null,          // open citation: {source, page, text, score}
  speak: false,
  level: 0,
  reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
};

const $ = (id) => document.getElementById(id);

const el = {
  pill: $("pill"),
  pillText: $("pill-text"),
  link: $("link"),
  linkText: $("link-text"),
  documents: $("stat-documents"),
  chunks: $("stat-chunks"),
  model: $("stat-model"),
  uptime: $("stat-uptime"),
  stream: $("stream"),
  hint: $("hint"),
  meter: $("meter"),                // the whole figure: aria-hidden and the caption live here
  meterCaption: $("meter-caption"),
  bars: [...$("meter").querySelectorAll("i")],   // the sixteen measured marks
  files: $("files"),
  log: $("log"),
  history: $("history"),
  step: $("step"),
  followup: $("followup"),
  input: $("ask-input"),
  askBtn: $("ask-btn"),
  btnMic: $("btn-mic"),
  speakOpt: $("opt-speak"),
  reindexBtn: $("btn-reindex"),
  clearBtn: $("btn-clear"),
  fileInput: $("file-input"),
  dropzone: $("dropzone"),
  dragveil: $("dragveil"),
  toast: $("toast"),
};

// ------------------------------------------------------------------ rendering
// Each panel is a function of `state`. Rendering is idempotent: call it whenever
// anything changes and the DOM ends up describing the current store.

function renderChrome() {
  const shown = state.claim ?? state.state;
  document.body.dataset.state = shown;
  el.pillText.textContent = shown;

  el.link.dataset.connected = String(state.connected);
  el.linkText.textContent = state.connected
    ? `live · ${state.stats?.clients ?? 1} client${state.stats?.clients === 1 ? "" : "s"}`
    : "reconnecting…";

  const s = state.stats;
  el.documents.textContent = s ? s.documents : "–";
  el.chunks.textContent = s ? s.chunks : "–";
  /* A deployed HELIOS often has retrieval but no model: the container cannot reach
     HELIOS_OLLAMA_URL, and /ask answers 503. Saying "llama3.2 · no model" on the tile is
     the difference between "the assistant is broken" and "point it at a model", and it is
     the only place a browser reader can see the difference before asking and failing. */
  el.model.textContent = s
    ? `${s.model.replace(":3b", "")}${s.model_reachable === false ? " · no model" : ""}`
    : "–";
  el.model.title = s?.model_url ?? "";
  el.uptime.textContent = s ? humanDuration(s.uptime_seconds) : "–";

  const open = state.followupOpen > 0;
  el.followup.dataset.on = String(open);
  el.followup.textContent = open
    ? `follow-up open ${Math.ceil(state.followupOpen)}s`
    : "follow-up closed";

  el.step.dataset.live = String(state.pending !== null);
  el.step.textContent = state.pending ? state.pending.step : "";

  /* The mic button carries two facts the reader cannot otherwise see: whether the service
     can transcribe at all (voice_enabled is core.stt on the server, not something this page
     can test), and whether this page is holding the microphone right now. Both are painted
     from the store rather than from the click handler, so a failed pullStats or a dropped
     clip puts the button back where it belongs. */
  const voiceOn = !!state.stats?.voice_enabled;
  const recording = state.recording !== null;
  /* Recording is not a reason to disable the button — the button IS the stop control. What
     does disable it is another ask in flight, so a clip cannot be recorded while the service
     is busy answering something else and the mic ends up queued behind a fetch nobody asked for. */
  el.btnMic.disabled = !voiceOn || (state.pending !== null && !recording);
  el.btnMic.dataset.recording = String(recording);
  el.btnMic.setAttribute("aria-pressed", String(recording));
  el.btnMic.textContent = recording
    ? `listening ${Math.floor((Date.now() - state.recording.startedAt) / 1000)}s`
    : voiceOn ? "Ask by voice" : "voice off";
  el.btnMic.title = !voiceOn
    ? "speech-to-text is off in this service (Whisper not loaded)"
    : recording ? "stop and send the clip" : "record a question and send it to POST /voice";
}

function renderMessages() {
  el.stream.replaceChildren();
  if (!state.messages.length) {
    el.stream.append(el.hint);
    return;
  }

  for (const m of state.messages) {
    const wrap = document.createElement("div");
    wrap.className = m.kind === "you" ? "msg msg--you" : "msg msg--answer";

    const meta = document.createElement("div");
    meta.className = "meta";
    const time = document.createElement("time");
    time.dateTime = new Date(m.at).toISOString();
    time.textContent = clock(m.at);
    meta.append(time);

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    if (m.kind === "you") {
      bubble.textContent = m.text;
      wrap.append(meta, bubble);
      el.stream.append(wrap);
      continue;
    }

    // An answer carries its proof: intent, whether anything was retrieved, and a
    // chip per passage, each one a button that opens the passage itself.
    if (m.label) meta.append(badge(m.label, false));
    if (m.grounded !== undefined) meta.append(badge(m.grounded ? "cited" : "no context", m.grounded));
    if (m.intent) meta.append(badge(m.intent, false));
    if (m.details?.length) meta.append(badge(`${m.details.length} passages`, false));

    bubble.textContent = m.text;
    // The caret is the only honest "still working" indicator here: brain.py calls Ollama
    // with stream:False, so the answer text arrives whole in the `done` frame.
    if (m.streaming) bubble.dataset.streaming = "true";
    wrap.append(meta, bubble);

    if (m.details?.length) {
      const cites = document.createElement("div");
      cites.className = "cites";
      // `details` is the field every answer builder writes (askStream's `done` frame and
      // the bus `answer` frame both carry Answer.to_dict()'s "hits"). It is the same array
      // the passage lookup below compares against, so the chips and the quote read one
      // list, not two copies that could drift.
      m.details.forEach((hit) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "cite";
        // Below web/app.py's retrieval threshold the match is weak; say so on the chip
        // rather than presenting every hit as equally trustworthy.
        chip.dataset.weak = String(hit.score < 0.32);
        chip.title = `${hit.source}${hit.page != null ? ` p.${hit.page}` : ""} — relevance ${hit.score.toFixed(2)}`;
        chip.append(document.createTextNode(shortName(hit.source)));
        const score = document.createElement("span");
        score.className = "score";
        score.textContent = hit.score.toFixed(2);
        chip.append(score);
        chip.dataset.open = String(state.passage === hit);
        chip.addEventListener("click", () => {
          state.passage = state.passage === hit ? null : hit;
          renderMessages();
        });
        cites.append(chip);
      });
      wrap.append(cites);

      // The open passage reads as a quote, under the chip that opened it.
      if (state.passage && m.details.includes(state.passage)) {
        const hit = state.passage;
        const p = document.createElement("p");
        p.className = "passage";
        p.textContent =
          `${hit.source}${hit.page != null ? ` · page ${hit.page}` : ""} · relevance ${hit.score.toFixed(2)}\n\n${hit.text}`;
        wrap.append(p);
      }
    }

    el.stream.append(wrap);
  }
  el.stream.scrollTop = el.stream.scrollHeight;
}

function renderFiles() {
  el.files.replaceChildren();
  if (!state.files.length) {
    const li = document.createElement("li");
    li.className = "file";
    li.innerHTML = "<span class='name' style='color:var(--dim)'>no papers yet</span>";
    el.files.append(li);
    return;
  }

  for (const f of state.files) {
    const li = document.createElement("li");
    li.className = "file";
    li.dataset.source = f.source;
    li.dataset.highlight = String(!!state.topSource && f.source === state.topSource);

    const name = document.createElement("span");
    name.className = "name";
    name.textContent = f.source;

    const facts = document.createElement("span");
    facts.className = "facts";
    facts.dataset.unindexed = String(!f.indexed);
    facts.textContent = f.indexed
      ? `${f.chunks} chunks · ${f.pages.length} page${f.pages.length === 1 ? "" : "s"}`
      : "on disk, not indexed";

    const kill = document.createElement("button");
    kill.type = "button";
    kill.className = "kill";
    kill.textContent = "delete";

    li.append(name, facts, kill);
    el.files.append(li);
  }
}

function renderLog() {
  el.log.replaceChildren();
  for (const line of state.activity) {
    const li = document.createElement("li");
    const time = document.createElement("time");
    time.dateTime = new Date(line.at).toISOString();
    time.textContent = clock(line.at);
    li.append(time, " ", document.createTextNode(line.message));
    el.log.append(li);
  }
}

function renderHistory() {
  el.history.replaceChildren();
  if (!state.history.length) {
    const p = document.createElement("p");
    p.style.cssText = "margin:0;color:var(--dim);font-size:var(--fs-small)";
    p.textContent = "nothing asked yet";
    el.history.append(p);
    return;
  }

  for (const item of state.history) {
    const details = document.createElement("details");
    details.className = "entry";

    const summary = document.createElement("summary");
    const q = document.createElement("span");
    q.className = "q";
    q.textContent = item.asked;
    const when = document.createElement("span");
    when.className = "when";
    when.textContent = clock(item.at);
    summary.append(q, when);

    const body = document.createElement("div");
    body.className = "body";
    body.textContent = item.text;

    const meta = document.createElement("div");
    meta.className = "meta";
    meta.append(badge(item.grounded ? "cited" : "no context", item.grounded));
    if (item.sources?.length) meta.append(badge(shortName(item.sources[0]), false));
    // store.py keeps hits as the same list of passage dicts an answer carries, so this
    // is a length, not a number: `item.hits` is never an int.
    if (item.hits?.length) meta.append(badge(`${item.hits.length} passages`, false));

    details.append(summary, meta, body);
    el.history.append(details);
  }
}

function badge(text, on) {
  const b = document.createElement("span");
  b.className = "badge";
  b.dataset.on = String(!!on);
  b.textContent = text;
  return b;
}

// ---------------------------------------------------------------------- fetch
// One wrapper so every call reports failure the same way and a non-2xx never looks
// like a successful empty result.

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* a non-JSON error body is fine, the status is the point */ }
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return response.json();
}

async function pullStats() {
  try {
    state.stats = await api("/stats");
    state.followupOpen = state.stats.followup_open ?? 0;
    renderChrome();
  } catch (error) {
    toast(`could not read /stats: ${error.message}`);
  }
}

async function pullCorpus() {
  try {
    const body = await api("/corpus");
    state.files = body.files;
    state.papersDir = body.papers_dir;
    state.stats = { ...(state.stats ?? {}), ...body.stats };
    renderFiles();
    renderChrome();
  } catch (error) {
    toast(`could not read /corpus: ${error.message}`);
  }
}

async function pullHistory() {
  try {
    const body = await api(`/history?limit=${HISTORY_LIMIT}`);
    state.history = body.items;
    renderHistory();
  } catch (error) {
    toast(`could not read /history: ${error.message}`);
  }
}

// ----------------------------------------------------------------------- asks
/* /ask/stream is POST + SSE, which EventSource cannot do -- it only speaks GET. So this
   fetches and parses the stream itself: split on blank lines, read `event:` and `data:`.
   What comes out is progress frames and a final `done`, per this request only, so two
   browsers asking at once do not mix their progress into each other. */

async function askStream(query) {
  const pending = { query, step: "asking…", element: null };
  state.pending = pending;
  renderChrome();

  el.askBtn.disabled = true;
  el.input.disabled = true;

  pushMessage({ kind: "you", text: query, at: Date.now() });
  // A placeholder answer bubble, so the caret and the violet card appear immediately
  // rather than after the first progress frame.
  const placeholder = { kind: "answer", text: "", streaming: true, at: Date.now() };
  state.messages.push(placeholder);
  renderMessages();
  claimState("THINKING");
  // Recorded before the request, not after it: the bus answer frame can land before this
  // stream's `done`, and the echo guard has to already know about the question.
  lastSelfAsk = { query, channel: "web", at: Date.now() };

  let answer = null;
  let detail = "";

  try {
    const response = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // channel "web", not "voice": the web prompt asks for cited sentences and is
      // allowed 420 tokens. The voice one is capped at 200 and truncates an answer
      // meant to be read. See src/brain.py MAX_TOKENS.
      body: JSON.stringify({ q: query, channel: "web" }),
    });

    if (!response.ok || !response.body) {
      try {
        const body = await response.json();
        detail = typeof body.detail === "string" ? body.detail : detail;
      } catch { /* status is enough */ }
      throw new Error(detail || `HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let split;
      while ((split = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, split);
        buffer = buffer.slice(split + 2);
        const frame = parseSse(block);
        if (!frame) continue;
        if (frame.event === "done") answer = frame.data;
        else if (frame.event === "error") {
          /* web/app.py turns a model failure inside the stream into an `error` frame,
             because the HTTP status was already sent as 200 when the stream opened. The
             reason is in this frame or nowhere: dropping it is what made a provider
             refusal look like a blank bubble. */
          detail = frame.data?.message ?? "the stream reported a failure with no message.";
        } else onStreamFrame(frame);
      }
    }
  } catch (error) {
    // Nothing aborts this request, so every throw here is a real failure: a refused
    // connection, a non-2xx status, or a stream that died mid-answer.
    toast(`ask failed: ${error.message}`);
  } finally {
    state.pending = null;
    el.askBtn.disabled = false;
    el.input.disabled = false;
    releaseClaim();
    renderChrome();
  }

  // The placeholder becomes the answer. Answer.to_dict() carries the passages themselves
  // ("hits": list of {text, source, page, score}), so citations come straight from there
  // -- no extra request to read what an answer was built from.
  const index = state.messages.indexOf(placeholder);
  if (index !== -1) state.messages.splice(index, 1);

  if (answer?.text) {
    pushMessage({
      kind: "answer",
      text: answer.text,
      intent: answer.intent,
      grounded: answer.grounded,
      details: answer.hits ?? [],
      sources: answer.sources,
      at: Date.now(),
    });
    if (state.speak) speak(answer.text);
  } else {
    /* Two ways to land here with nothing to show: the stream ended without a `done`,
       or the model answered with empty text. Both used to render a blank violet card,
       which reads as "the page is broken" rather than "the model said nothing". Say
       which one happened, and include the server's reason when it gave one. */
    pushMessage({
      kind: "answer",
      text: detail
        || (answer ? `the model (${state.stats?.model ?? "configured model"}) returned an empty reply.`
                   : "no answer came back on this stream."),
      grounded: false,
      details: [],
      at: Date.now(),
    });
  }
  pullHistory();
}

function parseSse(block) {
  // A ": thinking" keep-alive has no event and no data; returning null skips it.
  let event = "message";
  const dataLines = [];
  for (const line of block.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
  }
  if (!dataLines.length) return null;
  try {
    return { event, data: JSON.parse(dataLines.join("\n")) };
  } catch {
    return null;
  }
}

// A progress frame from *this* request. These are private to it, which is why they may
// paint the step line without worrying about another client's question.
function onStreamFrame(frame) {
  const { event, data } = frame;
  if (event === "activity") state.pending.step = data.message ?? state.pending.step;
  else if (event === "hits") state.hits = data.count ?? 0;
  else if (event === "source") state.topSource = data.source ?? null;
  else if (event === "transcript") state.pending.step = `intent: ${data.intent}`;
  else if (event === "state") state.pending.step = data.state ?? state.pending.step;
  renderChrome();
}

function pushMessage(message) {
  if (state.messages.length > 120) state.messages.shift();
  state.messages.push(message);
  renderMessages();
}

/* The pill rule, same as main.py's: a `state` frame describes the service for everyone,
   so while this page is mid-request the pill belongs to this page. claimState holds it,
   releaseClaim hands it back. */
function claimState(value) {
  state.claim = value;
  renderChrome();
}

function releaseClaim() {
  state.claim = null;
}

// -------------------------------------------------------------------- events
let socket = null;
let backoff = 1000;
let reconnectTimer = null;
let lastSeq = 0;
let lastSelfAsk = null;   // {query, channel, at} -- what this page asked, for the echo guard

function connectEvents() {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(`${protocol}//${location.host}/events`);

  socket.addEventListener("open", async () => {
    state.connected = true;
    backoff = 1000;
    lastSeq = 0;              // bus seq restarts at 1 on every boot; never trust an old one
    logLine("connected to /events");
    // The bus is not a snapshot: boot's state and stats frames went out once, before
    // this client existed. Anything not re-sent has to be pulled.
    await pullStats();
    renderChrome();
  });

  socket.addEventListener("message", (raw) => {
    let frame;
    try {
      frame = JSON.parse(raw.data);
    } catch {
      return;
    }
    // `pong` carries no data key by design.
    if (!frame || typeof frame.event !== "string") return;
    lastSeq = frame.seq ?? lastSeq;
    applyFrame(frame);
  });

  socket.addEventListener("close", () => {
    state.connected = false;
    state.state = "OFFLINE";
    logLine("service unreachable -- retrying");
    renderChrome();
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connectEvents, backoff);
    backoff = Math.min(backoff * 2, 15000);   // a dead server is not hammered
  });

  socket.addEventListener("error", () => {
    // `close` follows, and that is where the retry lives.
  });
}

function applyFrame(frame) {
  const { event, data } = frame;

  switch (event) {
    case "state":
      state.state = data.state ?? state.state;
      if (!state.claim) renderChrome();
      else logLine(`state: ${data.state} (another client)`);
      break;

    case "stats":
      state.stats = { ...(state.stats ?? {}), ...data };
      renderChrome();
      break;

    case "hits":
      state.hits = data.count ?? 0;
      break;

    case "source":
      state.topSource = data.source ?? null;
      highlightSource();
      break;

    case "activity":
      logLine(data.message ?? "activity");
      break;

    case "transcript":
      logLine(`heard: ${data.query}`);
      break;

    case "answer": {
      /* _run_answer publishes the answer to the bus for everyone, *and* this page's own
         stream gets the same content in its `done` frame. Without this guard every
         question from this browser shows up twice. to_dict() carries no id, so the match
         is on what it does carry: same query, same channel, same moment. */
      const echo =
        lastSelfAsk &&
        data.channel === lastSelfAsk.channel &&
        data.query === lastSelfAsk.query &&
        Date.now() - lastSelfAsk.at < 15000;
      if (echo) break;

      // Somebody else's answer -- another browser tab, or the desktop overlay asking out
      // loud. Show it, because a shared corpus and a shared picture are the whole point
      // of the bus, but do not claim the pill and do not play audio: that belongs to
      // whoever asked.
      const from = data.channel === "voice" ? "asked by voice" : "another client";
      pushMessage({
        kind: "answer",
        text: data.text,
        intent: data.intent,
        grounded: data.grounded,
        details: data.hits ?? [],
        sources: data.sources,
        at: Date.now(),
        label: from,
      });
      pullHistory();
      break;
    }

    case "heartbeat":
      state.stats = {
        ...(state.stats ?? {}),
        clients: data.clients ?? state.stats?.clients,
        events_dropped: data.dropped ?? state.stats?.events_dropped,
      };
      renderChrome();
      break;

    default:
      break;
  }
}

/* Marks the library row the last answer's passages came from. The panel re-renders on
   every /corpus pull, so renderFiles has to re-apply it or the highlight survives only
   until the next upload. */
function highlightSource() {
  for (const li of el.files.querySelectorAll(".file")) {
    li.dataset.highlight = String(!!state.topSource && li.dataset.source === state.topSource);
  }
}

function logLine(message) {
  state.activity.unshift({ message, at: Date.now() });
  if (state.activity.length > 60) state.activity.pop();
  renderLog();
}

// --------------------------------------------------------------------- upload
async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;

  for (const file of files) {
    if (!/\.pdf$/i.test(file.name)) {
      toast(`${file.name}: only PDF files are accepted`);
      continue;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      toast(`${file.name}: over the 25 MB limit`);
      continue;
    }

    const form = new FormData();
    form.append("file", file, file.name);
    claimState("THINKING");
    state.pending = { query: file.name, step: `indexing ${file.name}…` };
    renderChrome();

    try {
      const result = await api("/upload", { method: "POST", body: form });
      toast(`${result.source}: ${result.chunks} chunks${result.replaced ? " (replaced)" : ""}`);
      await pullCorpus();
    } catch (error) {
      toast(`upload failed: ${error.message}`);
    } finally {
      state.pending = null;
      releaseClaim();
      renderChrome();
    }
  }
  await pullStats();
}

// Two clicks on delete, because DELETE /corpus/{name} is not undoable and the service
// itself refuses the call without confirm=true. A button that arms itself says so.
function armDelete(button, source) {
  if (button.dataset.armed === "true") {
    button.disabled = true;
    api(`/corpus/${encodeURIComponent(source)}?confirm=true`, { method: "DELETE" })
      .then((result) => {
        toast(result.removed_file ? `removed ${source}` : `${source} was not indexed`);
        return pullCorpus();
      })
      .catch((error) => {
        toast(`delete failed: ${error.message}`);
        button.disabled = false;
      });
    return;
  }
  button.dataset.armed = "true";
  button.textContent = "confirm";
  setTimeout(() => {
    if (button.isConnected) {
      button.dataset.armed = "false";
      button.textContent = "delete";
    }
  }, 4000);
}

el.files.addEventListener("click", (event) => {
  const button = event.target.closest(".kill");
  if (!button) return;
  const row = button.closest(".file");
  armDelete(button, row.dataset.source);
});

el.clearBtn.addEventListener("click", () => {
  if (el.clearBtn.dataset.armed === "true") {
    el.clearBtn.disabled = true;
    api("/history?confirm=true", { method: "DELETE" })
      .then((result) => {
        toast(`cleared ${result.removed} saved questions`);
        el.clearBtn.dataset.armed = "false";
        el.clearBtn.textContent = "Clear history";
        el.clearBtn.disabled = false;
        return pullHistory();
      })
      .catch((error) => {
        toast(`clear failed: ${error.message}`);
        el.clearBtn.disabled = false;
      });
    return;
  }
  el.clearBtn.dataset.armed = "true";
  el.clearBtn.textContent = "Confirm clear";
  setTimeout(() => {
    el.clearBtn.dataset.armed = "false";
    el.clearBtn.textContent = "Clear history";
  }, 4000);
});

el.reindexBtn.addEventListener("click", async () => {
  el.reindexBtn.disabled = true;
  claimState("THINKING");
  state.pending = { query: null, step: "reindexing papers/…" };
  renderChrome();
  try {
    const result = await api("/reindex", { method: "POST" });
    toast(`reindexed ${result.indexed.length} file${result.indexed.length === 1 ? "" : "s"}`);
    await Promise.all([pullCorpus(), pullStats()]);
  } catch (error) {
    toast(`reindex failed: ${error.message}`);
  } finally {
    state.pending = null;
    releaseClaim();
    el.reindexBtn.disabled = false;
    renderChrome();
  }
});

// ---------------------------------------------------------------- drag & drop
// The veil is the target: dropping a PDF onto a 300px panel is fiddly, dropping it
// anywhere on the page is not. dragover on the veil keeps it lit; drop hands off to
// uploadFiles.
let dragging = 0;

document.addEventListener("dragenter", (event) => {
  if (!event.dataTransfer?.types?.includes("Files")) return;
  dragging += 1;
  el.dragveil.hidden = false;
});

document.addEventListener("dragover", (event) => {
  if (!event.dataTransfer?.types?.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
});

document.addEventListener("dragleave", () => {
  dragging = Math.max(0, dragging - 1);
  if (!dragging) el.dragveil.hidden = true;
});

document.addEventListener("drop", (event) => {
  if (!event.dataTransfer?.files?.length) return;
  event.preventDefault();
  dragging = 0;
  el.dragveil.hidden = true;
  uploadFiles(event.dataTransfer.files);
});

el.fileInput.addEventListener("change", () => {
  uploadFiles(el.fileInput.files);
  el.fileInput.value = "";   // re-picking the same file has to fire again
});

// ----------------------------------------------------------------- the meter
/* Sixteen bars, each one measuring its own slice of the spectrum HELIOS is playing.
   Same rise-fast/fall-slow gains as WaveBars (src/hud.py): 0.62 up, 0.20 down.

   The difference from hud.py is the whole point of building it here. hud.py has one number
   -- the mic's RMS -- so it smears that scalar through a bell envelope and the row *reads*
   like a voice spectrum without measuring one. This page plays HELIOS's own speech, so an
   AnalyserNode is available and every bar gets a real measurement of its own band. No bell
   on top: a voice spectrum already falls off toward the top, and tilting measured energy by
   an envelope again would put the upper bars back into decoration.

   Heights go through transform: scaleY(), never height, so the browser composites instead
   of re-laying out 16 bars every frame. */

const BARS_UPD = 0.62;    // hud.py: gain when the bar is rising
const BARS_DOWN = 0.2;    // hud.py: gain when it is falling
const BAR_REST = 0.08;    // hud.py: the height a bar holds when nothing is measured

const JITTER = () => 0.935 + Math.random() * 0.215;  // hud.py's random.uniform(0.72, 1.15)

const levels = new Array(BAR_COUNT).fill(BAR_REST);
const measured = new Array(BAR_COUNT);   // reused per frame: the live path allocates nothing
let rafId = null;
let timerId = null;    // the reduced-motion clock: same tick, ten times a second
let audioContext = null;
let audioTap = null;   // {analyser, bins, edges} while something is playing through the meter
let meterOn = false;   // whether the last paint was a measurement or the idle row

/* There are exactly two states this loop can draw from: measured bands, or nothing.

   "Nothing" is 0.08 -- the same rest height hud.py uses -- and it is deliberately flat.
   The old code had an idle sweep for a LISTENING state, a wave that looked like it was
   listening. It never fired: LISTENING exists only inside main.py's own overlay, published
   through own_state, which is local and never goes on the bus. No frame on /events can put
   this page in LISTENING today. An animation that pretends to react to a microphone this
   page does not have is the exact thing a meter must not do, so it is gone, and the flat
   row is the honest one. (Step 5 gives the browser a real microphone; when it has one,
   that stream gets tapped here and the bars measure it instead of animating.)

   So the loop only earns its frames while something is playing: paintRest() settles the row
   and meterTick() stops itself, and startMeter() is what tapAudio() calls to wake it up. */
function paintRest() {
  for (let i = 0; i < BAR_COUNT; i += 1) {
    levels[i] = BAR_REST;
    el.bars[i].style.transform = `scaleY(${BAR_REST})`;
    el.bars[i].toggleAttribute("idle", true);
  }
  markMeter(false);   // boot calls this directly, so the caption has to follow it here too
}

function startMeter() {
  if (rafId === null && timerId === null) scheduleMeter();
}

/* prefers-reduced-motion does not get to make the meter blind -- the bars measure what
   HELIOS is saying, and hiding that would be hiding data, not motion. What the preference
   does get to remove is the shimmer: no per-frame jitter, ten updates a second instead of
   sixty. The state signal itself lives in the pill and the accent colours, which helios.css
   keeps in reduced motion too. */
function scheduleMeter() {
  if (state.reducedMotion) timerId = setTimeout(meterTick, 100);
  else rafId = requestAnimationFrame(meterTick);
}

function meterTick() {
  rafId = null;
  timerId = null;
  const live = audioTap ? readBands(audioTap, measured) : null;
  const jitter = state.reducedMotion ? () => 1 : JITTER;   // per bar, like hud.py
  let measuredNow = false;

  for (let i = 0; i < BAR_COUNT; i += 1) {
    const target = live ? live[i] * jitter() : BAR_REST;
    const gain = target > levels[i] ? BARS_UPD : BARS_DOWN;
    levels[i] += (target - levels[i]) * gain;
    const height = Math.max(BAR_REST, Math.min(1, levels[i]));
    /* "at rest" is decided by the height the bar actually drew, not by whether something is
       tapped: a clip is silent between words (64% of HELIOS's own speech is sounding frames),
       and a bar sitting at rest height mid-clip should wear the soft fill it wears when nothing
       is playing at all. Colour alone is the difference between "measured quiet" and "nothing
       measured", which is the difference a reader can actually see. */
    const atRest = levels[i] <= BAR_REST + 0.002;
    if (!atRest) measuredNow = true;
    el.bars[i].style.transform = `scaleY(${height})`;
    el.bars[i].toggleAttribute("idle", atRest);
  }

  markMeter(measuredNow);

  /* Nothing playing and every bar back at rest height: stop the loop instead of repainting
     the same 0.08 sixty times a second. This page is meant to sit open all day and reach a
     phone in Step 6, and a row that is not measuring anything should not cost a frame.
     startMeter() picks it back up the instant something is tapped. */
  if (live === null && !measuredNow) {
    paintRest();
    return;
  }
  scheduleMeter();
}

/* Whether the row is showing a measurement or its idle shape, said once per change.

   The bars are a measurement of real audio, so index.html does not hide them the way it
   hides decoration: they are hidden only while every one of them sits at rest height, which
   is the state where they carry no information. The caption names the Hz span too, because
   "spectrum" on its own invites a reader to assume it covers hearing -- it covers 0-4 kHz,
   which is where 85.7% of HELIOS's voice power is and where the top band actually lands at
   this machine's sample rate. Text wears the page's text colour (helios.css), never the
   state colour the bars wear. */
function markMeter(on) {
  if (meterOn === on) return;
  meterOn = on;
  el.meter.setAttribute("aria-hidden", on ? "false" : "true");
  el.meterCaption.textContent = on ? meterSpan() : "spectrum · idle";
}

function meterSpan() {
  const context = audioTap?.context ?? audioContext;
  if (!audioTap || !context) return `0-${SPEECH_TOP_HZ / 1000} kHz`;
  /* A bin's frequency is bin index x nyquist / bin count, read off the edges this graph was
     built with rather than off SPEECH_TOP_HZ, which is only what the layout aims at. Rounded
     DOWN to 0.1 kHz, so the caption can only claim a span the bars actually measured: 4031 Hz
     reports as 4.0, a 3984 Hz layout would have reported 3.9 (bandTopBin's ceiling is what
     keeps it from landing there), and a sample rate too low to reach 4 kHz says the shorter
     true span instead of the target. The context comes off the tap, because the microphone
     graph runs on its own 16 kHz context (tapMicrophone) while playback uses the 48 kHz one. */
  const coveredHz = (audioTap.edges[BAR_COUNT] / audioTap.bins.length)
    * (context.sampleRate / 2);
  return `0-${(Math.floor(coveredHz / 100) / 10).toFixed(1)} kHz`;
}

/* Group the FFT bins into 16 bands and map each band's mean to 0..1.

   getFloatFrequencyData is used rather than getByteFrequencyData on purpose: the byte
   version squeezes -100..-30 dB into 0..255, so anything louder than -30 dB saturates
   and a normal voice tops out at a fraction of the row. Here each band is measured in dB
   (a log average, which is what "how loud is this band" means) instead of a linear mean a
   few loud bins would dominate. Bin edges follow a power curve because speech energy is
   dense at the bottom and thin at the top; 16 equal slices would leave the top ones empty.

   THE WINDOW IS MEASURED, NOT CHOSEN. Decoding HELIOS's own /tts output (7.7 s, 24 kHz
   mono, peak -2.3 dBFS) and framing it exactly as an AnalyserNode does -- Hann window, dB
   normalised so a full-scale sine reads 0 -- gives, over the 924 frames that are actually
   sounding (64% of the clip; the rest is the gaps between words):

     time RMS      median -20.8   p90 -15.2   max -11.1 dBFS
     0-125 Hz      median -37.5
     125-250 Hz    median -28.8   <- the loudest octave
     250-500 Hz    median -30.0
     500-1000 Hz   median -47.6
     1-2 kHz       median -54.1
     2-4 kHz       median -57.5
     4-8 kHz       median -69.6   <- where a -70 dB floor puts it, i.e. zero

   -70..-18 was a guess, and it failed invisibly: the whole voice sits within 20 dB of the
   ceiling, so everything above 500 Hz rounded down to 0.0 and six of sixteen bars never
   moved. -90..-18 maps this voice onto heights 0.44..0.88 -- nothing pegged, nothing dead. */
const FFT_FLOOR_DB = -90;
const FFT_TOP_DB = -18;

function readBands(tap, out) {
  tap.analyser.getFloatFrequencyData(tap.bins);
  for (let i = 0; i < BAR_COUNT; i += 1) {
    const lo = tap.edges[i];
    const hi = tap.edges[i + 1];
    let sum = 0;
    let n = 0;
    for (let b = lo; b < hi; b += 1) {
      // A bin the analyser never filled reads as -Infinity; treat that as silence.
      const db = Number.isFinite(tap.bins[b]) ? tap.bins[b] : FFT_FLOOR_DB;
      sum += db;
      n += 1;
    }
    if (!n) { out[i] = 0; continue; }
    const db = sum / n;
    out[i] = Math.max(0, Math.min(1, (db - FFT_FLOOR_DB) / (FFT_TOP_DB - FFT_FLOOR_DB)));
  }
  return out;
}

/* fftSize is a trade, and the measurement picked one side.

   The analyser refreshes once per 128-sample render quantum no matter how long its window
   is, so a longer window buys frequency resolution and spends time resolution. Bin width is
   sampleRate / fftSize, and a browser's AudioContext runs at 48 kHz even when the clip being
   played is 24 kHz (edge-tts output is 24 kHz mono):

     fftSize  bins at 48 kHz   top band lands at   bins owned per band   dead  pegged
       256      187.5 Hz          4093 Hz          0 0 1 1 1 2 1 1 ...     0     2
       512       93.4 Hz          4016 Hz          1 1 1 2 2 2 2 3 ...     0     0
      1024       46.8 Hz          4023 Hz          1 2 3 3 4 5 5 5 ...     0     0
      2048       23.4 Hz          4004 Hz          2 4 6 6 8 9 10 11...    0     0

   256 is disqualified, and not by taste: two of the sixteen bands owned ZERO bins -- two
   bars measuring nothing -- and the two lowest bars pegged at 1.00. It also cannot resolve a
   voice at all: a fundamental sits at 85-180 Hz and 187.5 Hz bins cannot separate it from
   silence. 2048 averages the profile flat (every height drops toward 0.3-0.7). 1024 is the
   choice: 46.8 Hz bins, 1-9 bins per band, and the measured band swing (p90 - p10) is 0.81
   against 512's 0.83 -- so the bars move just as much while actually resolving the voice.
   21.3 ms per window, against speech formants that move over 50-100 ms, so the time it spends
   is time the meter does not need. */
const FFT_SIZE = 1024;

/* Tap an AudioElement through the shared audio graph so the bars show what is actually
   being heard. The MediaElementSource node is created once per element (creating a
   second one for the same element throws), and the element is the only thing that can
   feed it. */
function tapAudio(audio) {
  try {
    if (!audioContext) audioContext = new AudioContext();
    if (audioContext.state === "suspended") audioContext.resume();
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0.72;
    const source = audioContext.createMediaElementSource(audio);
    source.connect(analyser);
    analyser.connect(audioContext.destination);
    const bins = analyser.frequencyBinCount;
    audioTap = {
      analyser,
      bins: new Float32Array(bins),
      edges: bandEdges(bins, audioContext.sampleRate / 2),
      source,
      context: audioContext,
    };
    startMeter();
  } catch (error) {
    // A blocked or unavailable audio graph must not break playback: the row simply stays at
    // its rest height, which is what it was before anything was playing.
    audioTap = null;
  }
}

/* The microphone version of the same tap, and the reason the idle sweep was deleted:
   this is the measurement that sweep was pretending to be.

   Differences from tapAudio, each one deliberate:
   * a MediaStreamSource instead of a MediaElementSource, because a microphone is a stream;
   * the analyser is NOT connected to destination. HELIOS's speech already reaches the
     speakers through the playback tap; feeding the mic graph to them as well is a howl,
     and the analyser reads its own output, which is a meter measuring itself;
   * the capture context is the mic's own 16 kHz one (see toggleMic), not the 48 kHz
     playback context, so it is stored on the tap and meterSpan() reads it from there.

   At 16 kHz / fftSize 1024 the bins are 512 wide of 15.6 Hz and the layout tops out on
   bin 256, i.e. 4000 Hz exactly -- the same 0-4 kHz span the caption names, with 1-24 bins
   per band. Finer resolution than the playback path gets, because the rate is lower. */
function tapMicrophone(stream, context) {
  try {
    const analyser = context.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0.72;
    const source = context.createMediaStreamSource(stream);
    source.connect(analyser);
    const bins = analyser.frequencyBinCount;
    audioTap = {
      analyser,
      bins: new Float32Array(bins),
      edges: bandEdges(bins, context.sampleRate / 2),
      source,
      context,
    };
    startMeter();
  } catch {
    // A meter that cannot read the mic is a meter at rest. Recording still works, and
    // the clip that reaches /voice does not depend on this graph.
    audioTap = null;
  }
}

/* Sixteen band edges in bins, laid out in Hz rather than as a fraction of the bin count,
   so the meter reads the same on a 44.1 kHz laptop and a 48 kHz interface.

   Measured to stop at 4 kHz, not 8 kHz: 85.7% of HELIOS's voice power is under 4 kHz and
   96.8% under 8 kHz, and the 2-4 kHz octave is already 29 dB quieter than the 125-250 Hz
   one. Spread over 8 kHz, six of the sixteen bars owned only near-silent bins and drew
   0.0 forever -- sixteen bars where ten were measuring. Over 4 kHz the same sixteen bars
   come out 0.73 0.85 0.88 0.82 0.72 0.57 0.49 0.49 0.54 0.48 0.48 0.48 0.45 0.44 0.46 0.44:
   a head-heavy voice profile with no dead bar and no pegged bar, which is the shape a
   spectrum is supposed to have. Bins above 4 kHz are not averaged into the last band at
   all -- a wide band of near-silence averaged with a couple of real bins reads as an empty
   bar, which is a meter that lies about the top of the voice. */
const SPEECH_TOP_HZ = 4000;

/* The bottom edge is bin 0, and that matters more than it looks. Band 0 is the DC bin plus
   a fraction of the first real one; it is not skipped, because the alternative was measured
   to break: starting at bin 1 with the old top-down clamp produced edges [1, 1, 3, 4, ...] at
   one geometry -- a band owning zero bins, i.e. a bar drawing 0 forever. The clamp below is
   built the other way round so that cannot happen at any fftSize or sample rate: the top edge
   is anchored, every edge is forced to be at least (16 - i) bins below it, and each is then
   clamped to stay below the edge above it. Invariant: edges is strictly increasing, so every
   band owns at least one bin, at 512 or 2048 bins, at 44.1 kHz or 48 kHz. */
/* Which bin the top of the layout lands on. Rounded UP on purpose, and the reason is a
   caption: at 48 kHz / fftSize 1024 a round gives bin 85 = 3984 Hz, so the bars would cover
   3984 Hz while every word about the meter says 4 kHz. Ceiling puts it on bin 86 = 4031 Hz,
   so the layout always covers at least its target and the caption can name the target without
   overstating it. Cost: at most one bin of extra reach, ~47 Hz. */
function bandTopBin(bins, nyquist) {
  return Math.min(bins, Math.max(BAR_COUNT, Math.ceil((SPEECH_TOP_HZ / nyquist) * bins)));
}

function bandEdges(bins, nyquist) {
  const top = bandTopBin(bins, nyquist);
  const edges = new Array(BAR_COUNT + 1);
  for (let i = 0; i <= BAR_COUNT; i += 1) {
    edges[i] = Math.round(Math.pow(i / BAR_COUNT, 1.6) * top);
  }
  edges[BAR_COUNT] = top;
  for (let i = BAR_COUNT - 1; i >= 0; i -= 1) {
    edges[i] = Math.min(edges[i], top - (BAR_COUNT - i));
    edges[i] = Math.max(0, Math.min(edges[i], edges[i + 1] - 1));
  }
  return edges;
}

function untapAudio() {
  if (!audioTap) return;
  try {
    audioTap.source.disconnect();
    audioTap.analyser.disconnect();
  } catch {
    /* already gone */
  }
  audioTap = null;
}

// ---------------------------------------------------------------------- voice
/* The browser's own microphone, POSTed to the same /voice the desktop overlay uses.

   Two things make this more than "press a button, send audio":

   1. The server decodes with Python's `wave` module (src/core.py wav_to_samples) and hands
      the samples straight to Whisper, which wants 16 kHz mono 16-bit. MediaRecorder on
      Chrome/Edge gives webm/opus, and there is no ffmpeg on this machine to decode it, so
      the browser has to produce the PCM itself: capture through a ScriptProcessorNode at a
      16 kHz AudioContext and write the RIFF/WAVE header by hand.
   2. The wake gate stays on the server. The browser does not look for "helios" in a
      transcript it cannot produce; it sends the clip and reads back woke/reason, which is
      the same decision the overlay's loop gets. Two doors that disagree about whether you
      addressed Helios is the bug report, so there is one door.

   The clip is push-to-talk: press once to start, press again to stop and send. That is the
   same choice main.py makes for its own push-to-talk key, and it is why require_wake=false
   here -- a deliberate recording is an explicit act, the way Enter is. Say "helios" anyway
   and it costs nothing. */

const CAPTURE_RATE = 16000;         // src/audio_listener.py SAMPLE_RATE; Whisper's expectation
const MAX_RECORD_SECONDS = 55;      // under MAX_WAV_BYTES: 55 s * 16000 * 2 = 1.76 MB
const MIN_RECORD_SECONDS = 0.4;     // shorter than this is a mis-click, not a question

let micSession = null;              // {stream, context, source, processor, chunks, samples, stopped}
let recordTimer = null;

async function toggleMic() {
  if (micSession) { stopRecording(); return; }
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("this browser has no microphone access (needs https:// or localhost)");
    return;
  }

  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (error) {
    // denied / no device / insecure context. All of them mean the same thing to the reader.
    toast(`microphone unavailable: ${error.message}`);
    return;
  }

  /* A separate context, at the rate the server needs. The playback context (tapAudio) runs
     at the device rate -- 48 kHz -- and a sampleRate is fixed when an AudioContext is built,
     so resampling in JS would be the fallback. Asking for 16000 up front means the PCM the
     processor hands over is already the shape wav_to_samples expects. Chrome accepts it for
     a plain getUserMedia graph; if a browser refuses, the downsample path below covers it. */
  let context = null;
  try {
    context = new AudioContext({ sampleRate: CAPTURE_RATE });
  } catch {
    try { context = new AudioContext(); } catch { context = null; }
  }
  if (!context || !context.createScriptProcessor) {
    stream.getTracks().forEach((track) => track.stop());
    toast("this browser cannot capture microphone PCM");
    return;
  }
  if (context.state === "suspended") await context.resume().catch(() => {});

  const source = context.createMediaStreamSource(stream);
  const processor = context.createScriptProcessor(4096, 1, 1);
  const session = {
    stream, context, source, processor,
    chunks: [], samples: 0, stopped: false, startedAt: Date.now(),
    rate: context.sampleRate,          // what it actually got, not what was asked for
  };
  micSession = session;

  processor.onaudioprocess = (event) => {
    if (session.stopped) return;
    const input = event.inputBuffer.getChannelData(0);
    // Copied, not referenced: the browser reuses that Float32Array buffer.
    session.chunks.push(new Float32Array(input));
    session.samples += input.length;
    if (session.samples / session.rate >= MAX_RECORD_SECONDS) stopRecording();
  };

  // The processor only runs if it is connected, and connecting it to destination would send
  // the microphone to the speakers -- a howl, and the wrong answer to "what am I hearing".
  // So the node is wired into the graph and its output is dropped into a zero-gain node.
  const sink = context.createGain();
  sink.gain.value = 0;
  session.sink = sink;
  source.connect(processor);
  processor.connect(sink);
  sink.connect(context.destination);

  /* The meter reads this stream instead of animating: the same AnalyserNode machinery
     tapAudio builds for HELIOS's own speech, fed by the microphone. Deliberately NOT
     connected to destination (see meterTick's comment on the idle sweep it replaces). */
  tapMicrophone(stream, context);

  state.recording = { startedAt: session.startedAt };
  state.pending = { query: null, step: "listening… press again to send" };
  claimState("LISTENING");
  renderChrome();
  recordTimer = setInterval(renderChrome, 250);   // the seconds on the button
}

function stopRecording() {
  const session = micSession;
  if (!session || session.stopped) return;
  session.stopped = true;
  micSession = null;
  clearInterval(recordTimer);
  recordTimer = null;

  const seconds = session.samples / session.rate;
  untapAudio();
  try { session.processor.disconnect(); } catch { /* already gone */ }
  try { session.source.disconnect(); } catch { /* already gone */ }
  try { session.sink.disconnect(); } catch { /* already gone */ }
  session.stream.getTracks().forEach((track) => track.stop());
  // The capture context is closed rather than kept: a 16 kHz context is only ever used here.
  session.context.close().catch(() => {});

  state.recording = null;

  if (seconds < MIN_RECORD_SECONDS) {
    releaseClaim();
    renderChrome();
    toast("too short to read — hold the button while you ask");
    return;
  }
  /* The claim hands over from LISTENING to THINKING rather than holding LISTENING through
     the upload: the microphone is closed at this point, and /voice publishes THINKING itself
     the moment it starts transcribing. Keeping LISTENING on the pill while the browser is
     only waiting on a fetch would be the meter-lying-about-the-mic problem again. */
  claimState("THINKING");
  sendClip(session);
}

/* Float32 (-1..1) from the processor -> int16 samples -> one 16 kHz mono RIFF/WAVE blob.
   The header is 44 bytes and hand-written because `wave` (Python) reads exactly this layout
   and nothing in this browser writes it. */
function wavBlob(chunks, captureRate, targetRate) {
  const frames = [];
  for (const chunk of chunks) frames.push(chunk);

  const total = frames.reduce((n, c) => n + c.length, 0);
  const pcm = targetRate === captureRate
    ? frames
    : [downsample(frames, captureRate, targetRate)];
  const samples = pcm.reduce((n, c) => n + c.length, 0);

  const data = new DataView(new ArrayBuffer(44 + samples * 2));
  const ascii = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) data.setUint8(offset + i, text.charCodeAt(i));
  };

  ascii(0, "RIFF");
  data.setUint32(4, 36 + samples * 2, true);      // file size - 8
  ascii(8, "WAVE");
  ascii(12, "fmt ");
  data.setUint32(16, 16, true);                   // fmt chunk size
  data.setUint16(20, 1, true);                    // PCM
  data.setUint16(22, 1, true);                    // mono
  data.setUint32(24, targetRate, true);
  data.setUint32(28, targetRate * 2, true);       // bytes per second
  data.setUint16(32, 2, true);                    // block align
  data.setUint16(34, 16, true);                   // bits per sample
  ascii(36, "data");
  data.setUint32(40, samples * 2, true);

  let at = 44;
  for (const chunk of pcm) {
    for (let i = 0; i < chunk.length; i += 1) {
      const v = Math.max(-1, Math.min(1, chunk[i]));
      data.setInt16(at, Math.round(v < 0 ? v * 32768 : v * 32767), true);
      at += 2;
    }
  }
  return new Blob([data], { type: "audio/wav" });
}

/* Only reached when the browser refused a 16 kHz context. Linear interpolation, no filter:
   aliasing above 8 kHz folds into the band Whisper reads, which is acceptable for a clip
   whose words live under 4 kHz (see SPEECH_TOP_HZ), and it keeps the byte count right. */
function downsample(frames, fromRate, toRate) {
  const joined = new Float32Array(frames.reduce((n, c) => n + c.length, 0));
  let at = 0;
  for (const chunk of frames) { joined.set(chunk, at); at += chunk.length; }

  const ratio = fromRate / toRate;
  const out = new Float32Array(Math.floor(joined.length / ratio));
  for (let i = 0; i < out.length; i += 1) {
    const src = i * ratio;
    const lo = Math.floor(src);
    const hi = Math.min(lo + 1, joined.length - 1);
    out[i] = joined[lo] + (joined[hi] - joined[lo]) * (src - lo);
  }
  return out;
}

async function sendClip(session) {
  const blob = wavBlob(session.chunks, session.rate, CAPTURE_RATE);
  session.chunks = [];
  if (blob.size > MAX_WAV_BYTES) {
    releaseClaim();
    renderChrome();
    toast(`clip too large: ${MAX_WAV_BYTES} bytes is the cap`);
    return;
  }

  const form = new FormData();
  form.append("file", blob, "utterance.wav");

  state.pending = { query: null, step: "transcribing…" };
  renderChrome();

  let body = null;
  let failure = "";
  try {
    // channel "voice" so the answer is built by the voice prompt and labelled as asked by
    // voice; require_wake=false because pressing a button to record is an explicit act, the
    // same reasoning main.py applies to its own push-to-talk key.
    body = await api("/voice?channel=voice&require_wake=false", { method: "POST", body: form });
    state.pending = { query: null, step: body.woke ? "answering…" : "listening…" };
  } catch (error) {
    failure = error.message;
  } finally {
    state.pending = null;
    releaseClaim();
    renderChrome();
  }

  if (failure) {
    toast(`/voice failed: ${failure}`);
    return;
  }

  const transcript = (body.transcript ?? "").trim();
  logLine(`voice: ${transcript || "no transcript"}`);

  if (!body.woke) {
    pushMessage({
      kind: "answer",
      text: `heard "${transcript || "nothing readable"}" — not sent on: ${body.reason}.`,
      grounded: false,
      details: [],
      at: Date.now(),
      label: "by voice",
    });
    return;
  }

  /* The guard has to be armed from the *query* the server used, not the transcript: the bus
     answer frame carries the wake-stripped query on channel "voice", and applyFrame's echo
     check compares exactly those two fields. Without this every voice question from this
     browser renders twice — once from the response, once from the bus. */
  lastSelfAsk = { query: body.query ?? transcript, channel: "voice", at: Date.now() };

  pushMessage({ kind: "you", text: transcript, at: Date.now() });
  const answer = body.answer ?? null;
  if (answer) {
    pushMessage({
      kind: "answer",
      text: answer.text,
      intent: answer.intent,
      grounded: answer.grounded,
      details: answer.hits ?? [],
      sources: answer.sources,
      at: Date.now(),
      label: "by voice",
    });
    if (state.speak) speak(answer.text);
  } else {
    pushMessage({
      kind: "answer", text: "no answer came back from /voice.",
      grounded: false, details: [], at: Date.now(), label: "by voice",
    });
  }
  // The server opened its follow-up window on a woke clip; read it back rather than guessing.
  pullStats();
  pullHistory();
}

// ----------------------------------------------------------------------- play
/* /tts returns an MP3 blob. Playing it through an AudioElement is what gives the meter
   something real to draw, so the element is tapped before play() and released when the
   clip ends. SPEAKING is claimed for the whole clip, which is how the browser takes the
   pill for its own speech the same way main.py takes it for its own playback. */
async function speak(text) {
  let audio = null;
  try {
    const response = await fetch("/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) {
      let detail = "";
      try {
        const body = await response.json();
        detail = typeof body.detail === "string" ? body.detail : "";
      } catch { /* audio endpoints can fail with a plain body */ }
      throw new Error(detail || `HTTP ${response.status}`);
    }
    const url = URL.createObjectURL(await response.blob());
    audio = new Audio(url);
    claimState("SPEAKING");
    renderChrome();
    tapAudio(audio);   // the bars read this clip's spectrum while it plays
    audio.addEventListener("ended", () => {
      URL.revokeObjectURL(url);
      untapAudio();
      releaseClaim();
      renderChrome();
    });
    await audio.play();
  } catch (error) {
    // Synthesis reaches Microsoft's servers; offline it fails, and that is not an
    // answer failure, so it must not swallow the answer.
    untapAudio();
    toast(`speech unavailable: ${error.message}`);
    releaseClaim();
    renderChrome();
  }
}

// ----------------------------------------------------------------- form wiring
$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = el.input.value.trim();
  if (!query) return;
  if (query.length > MAX_QUERY_CHARS) {
    toast(`that is over the ${MAX_QUERY_CHARS} character limit`);
    return;
  }
  el.input.value = "";
  askStream(query);
});

el.speakOpt.addEventListener("change", () => {
  state.speak = el.speakOpt.checked;
});

el.btnMic.addEventListener("click", () => {
  toggleMic();
});

document.addEventListener("keydown", (event) => {
  // Escape closes an open citation, and stops the browser speaking.
  if (event.key !== "Escape") return;
  if (state.passage) {
    state.passage = null;
    renderMessages();
    return;
  }
  if (socket?.readyState === WebSocket.OPEN) socket.send("ping");
});

// ----------------------------------------------------------------------- toast
let toastTimer = null;

function toast(message) {
  el.toast.textContent = message;
  el.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.toast.hidden = true;
  }, 5000);
}

// ------------------------------------------------------------------ formatting
function clock(at) {
  return new Date(at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function humanDuration(seconds) {
  if (seconds == null) return "–";
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${secs}s`;
  return `${secs}s`;
}

function shortName(source) {
  return source.replace(/\.pdf$/i, "").replace(/_/g, " ");
}

// ------------------------------------------------------------------------ boot
renderChrome();
renderFiles();
renderMessages();
connectEvents();
pullCorpus();
pullHistory();
/* The meter starts parked: the row is drawn at its rest height and no frames are spent on
   it. tapAudio() wakes it, and the tick parks it again once the bars have fallen. */
paintRest();
