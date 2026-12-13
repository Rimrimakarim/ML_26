"use strict";
const $ = id => document.getElementById(id);
const colors = ["white", "blue", "green", "red", "black", "gold"];
const names = ["Putih", "Biru", "Hijau", "Merah", "Hitam", "Emas"];
let credentials = null, socket = null, state = null, pending = false, reconnectTimer = null;
let draft = null, inspected = null, feedback = "";
try { credentials = JSON.parse(sessionStorage.getItem("arena-seat")); } catch (_) {}

function element(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function error(message) { $("error").textContent = message; $("error").hidden = !message; }
function legal(id) { return id !== null && state.legal_actions.some(a => a.id === id); }
function playerName(seat) { return seat === state.ai_seat ? `AI · kursi ${seat + 1}` : seat === state.you ? `Kamu · kursi ${seat + 1}` : `Pemain ${seat + 1}`; }
function own() { return state.players[state.you]; }
function contextReason(phase = "primary") {
  if (state.result) return "Pertandingan sudah selesai.";
  if (socket?.readyState !== WebSocket.OPEN) return "Sambungan terputus. Tunggu tersambung kembali.";
  if (pending) return "Pilihan sedang dikirim…";
  if (state.paused) return "Permainan dijeda sampai semua pemain tersambung.";
  if (state.current_player !== state.you) return `Menunggu ${playerName(state.current_player)}. Kamu boleh melihat kartu dan merencanakan pilihan.`;
  if (state.phase !== phase) return state.phase === "return" ? "Kembalikan kelebihan permata dari persediaanmu dahulu." : state.phase === "noble" ? "Pilih satu bangsawan dahulu." : "Pilihan ini diselesaikan pada akhir giliran.";
  return "";
}
async function api(path, body) {
  const response = await fetch(path, {method: body === undefined ? "GET" : "POST", headers: {"Content-Type": "application/json", ...(credentials ? {Authorization: `Bearer ${credentials.token}`} : {})}, ...(body === undefined ? {} : {body: JSON.stringify(body)})});
  const value = await response.json();
  if (!response.ok) throw new Error(value.message || "Permintaan gagal. Periksa kode ruang dan sambungan.");
  return value;
}
async function enter(path, body = {}) {
  try { error(""); credentials = await api(path, body); sessionStorage.setItem("arena-seat", JSON.stringify(credentials)); connect(); }
  catch (e) { error(e.message); }
}
$("create").onclick = () => enter("/rooms", {human_count: Number($("player-count").value) - 1});
$("player-count").onchange = () => { const n = Number($("player-count").value); $("setup-hint").textContent = `${({2: 4, 3: 5, 4: 7})[n]} token per warna · 5 emas · ${n + 1} bangsawan`; };
$("join-form").onsubmit = event => { event.preventDefault(); enter(`/rooms/${$("room-code").value.trim().toUpperCase()}/join`); };
$("copy").onclick = async () => { try { await navigator.clipboard.writeText(credentials.room); $("copy").textContent = "Tersalin"; } catch (_) { error(`Kode ruang: ${credentials.room}`); } };
$("leave").onclick = () => {
  if (state?.started && !state.result && !confirm("Keluar akan menjeda pertandingan. Lanjutkan?")) return;
  sessionStorage.removeItem("arena-seat"); credentials = null; clearTimeout(reconnectTimer); socket?.close(); location.reload();
};
$("ready").onclick = async () => {
  try { render(await api(`/rooms/${credentials.room}/ready`, {ready: !state.lobby.find(p => p.seat === state.you).ready, consent: $("consent").checked, experience: $("experience").value})); error(""); }
  catch (e) { error(e.message); }
};
$("start").onclick = async () => { try { render(await api(`/rooms/${credentials.room}/start`, {})); error(""); } catch (e) { error(e.message); } };
$("clear-draft").onclick = () => { draft = null; feedback = ""; error(""); renderChoices(); };
$("confirm-turn").onclick = () => { const choice = describeDraft(); if (!choice.reason && choice.id !== null) act(choice.id); };
$("close-detail").onclick = () => $("card-dialog").close();
$("card-dialog").addEventListener("click", event => { if (event.target === $("card-dialog")) { const r = event.target.getBoundingClientRect(); if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) event.target.close(); } });

function connect() {
  if (!credentials) return;
  $("welcome").hidden = true; $("arena").hidden = false;
  $("room-title").textContent = credentials.room;
  $("connection").textContent = "Menyambungkan…";
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws/${credentials.room}`);
  socket = ws;
  ws.onopen = () => { ws.send(JSON.stringify({token: credentials.token})); $("connection").textContent = "Tersambung"; };
  ws.onmessage = event => {
    const message = JSON.parse(event.data);
    pending = false;
    if (message.state) render(message.state);
    if (message.event === "action_rejected") error(message.message);
  };
  ws.onclose = event => {
    if (socket !== ws || !credentials) return;
    $("connection").textContent = "Sambungan terputus · permainan dijeda";
    pending = false; draft = null;
    if (state) render(state);
    if (event.code === 1008) { error("Ruang atau kursi tidak lagi tersedia. Keluar lalu buat atau gabung ruang kembali."); return; }
    if (event.code === 4001) { error("Kursi ini dibuka pada sambungan lain."); return; }
    reconnectTimer = setTimeout(connect, 2000);
  };
}
function act(id) {
  if (pending || socket?.readyState !== WebSocket.OPEN || !legal(id)) return;
  pending = true; draft = null; feedback = ""; error(""); $("card-dialog").close();
  socket.send(JSON.stringify({event: "action_requested", payload: {action_id: id, state_version: state.state_version, request_id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}_${Math.random().toString(36).slice(2)}`}}));
  renderChoices();
}
function pick(value) {
  draft = value; feedback = ""; error(""); $("card-dialog").close(); renderChoices();
  $("confirm-turn").focus({preventScroll: true});
}
function pickGem(color) {
  error("");
  if (pending) return;
  if (state.phase === "return" && state.current_player === state.you) { feedback = "Kembalikan permata dari kotak Permatamu, bukan dari bank."; renderChoices(); return; }
  if (color === 5) { feedback = "Emas didapat saat mencadangkan kartu, selama emas masih tersedia di bank."; renderChoices(); return; }
  if (!state.bank[color]) { feedback = `${names[color]} sedang habis di bank.`; renderChoices(); return; }
  if (draft?.kind !== "gems") draft = {kind: "gems", counts: [0,0,0,0,0]};
  const total = draft.counts.reduce((a,b) => a+b, 0);
  if (draft.counts[color] >= state.bank[color]) feedback = `Semua ${names[color]} yang tersedia sudah dipilih.`;
  else if (total >= 3) feedback = "Maksimal 3 permata per aksi. Klik keping pilihanmu untuk mengurangi atau tekan Batal pilih.";
  else { draft.counts[color]++; feedback = ""; }
  renderChoices(`bank-${color}`);
}
function pickReturn(color) {
  if (!own().tokens[color]) return;
  if (state.phase !== "return" || state.current_player !== state.you) { feedback = `Kamu memiliki ${own().tokens[color]} ${names[color]}. Ambil permata baru dari bank di atas.`; renderChoices(); return; }
  pick({kind: "return", color});
}
function locate(ref) {
  if (!ref) return null;
  if (ref.source === "market") return state.visible[ref.tier]?.[ref.slot] || null;
  if (ref.source === "reserve") return own().reserves[ref.slot] || null;
  if (ref.source === "noble") return state.nobles[ref.slot] || null;
  return null;
}
function refId(ref, kind) {
  if (ref.source === "market") return (kind === "buy" ? 30 : 45) + 4 * ref.tier + ref.slot;
  if (ref.source === "reserve") return 42 + ref.slot;
  if (ref.source === "deck") return 57 + ref.tier;
  return 67 + ref.slot;
}
function operationReason(ref, kind) {
  const context = contextReason(kind === "noble" ? "noble" : "primary");
  if (context) return context;
  const id = refId(ref, kind), card = locate(ref);
  if (ref.source !== "deck" && (!card || card.id !== ref.cardId)) return "Kartu sudah berubah. Pilih kembali dari meja.";
  if (kind === "buy") {
    const pay = ArenaInteraction.payment(card, own());
    if (pay.missing) return `Masih kurang ${pay.missing} token setelah bonus, permata, dan emasmu diperhitungkan.`;
  }
  if (kind === "reserve") {
    if (own().reserves.filter(Boolean).length >= 3) return "Cadanganmu sudah penuh (3/3). Beli salah satunya sebelum mencadangkan lagi.";
    if (ref.source === "deck" && !state.deck_counts[ref.tier]) return "Dek tingkat ini sudah habis.";
  }
  if (kind === "noble" && !legal(id)) return "Bonus permanenmu belum memenuhi syarat bangsawan ini.";
  return legal(id) ? "" : "Pilihan ini tidak tersedia pada fase sekarang.";
}
function describeDraft() {
  if (!draft) {
    if (legal(60)) return {id: 60, title: "Tidak ada aksi utama yang tersedia", hint: "Giliran dapat dilewati karena semua aksi lain tidak tersedia.", reason: contextReason(), button: "Lewati giliran"};
    const hint = state.phase === "return" ? "Klik token di kotak Permatamu untuk memilih yang ingin dikembalikan." : state.phase === "noble" ? "Klik salah satu bangsawan yang memenuhi syarat, lalu konfirmasi pilihanmu." : "Klik permata di bank, atau klik kartu untuk membeli dan mencadangkan.";
    return {id: null, title: state.phase === "return" && state.current_player === state.you ? "Pilih permata yang ingin dikembalikan" : state.phase === "noble" && state.current_player === state.you ? "Pilih satu bangsawan di meja" : "Susun giliranmu di meja", hint, reason: contextReason(state.phase), button: "Konfirmasi pilihan"};
  }
  if (draft.kind === "gems") {
    const id = ArenaInteraction.tokenAction(draft.counts);
    const reason = contextReason() || ArenaInteraction.tokenReason(draft.counts, state.bank, names) || (!legal(id) ? "Pilih kombinasi permata yang sesuai aturan." : "");
    const count = draft.counts.reduce((a,b) => a+b,0), after = own().tokens.reduce((a,b) => a+b,0) + count;
    return {id, title: `Ambil ${count} permata pilihanmu`, reason, button: "Ambil permata", hint: after > 10 ? `Totalmu menjadi ${after}. Setelah mengambil, pilih ${after-10} permata untuk dikembalikan.` : `Total permatamu setelah mengambil: ${after}/10.`};
  }
  if (draft.kind === "return") return {id: 61 + draft.color, title: `Kembalikan 1 ${names[draft.color]}`, reason: contextReason("return") || (!legal(61+draft.color) ? "Permata ini tidak bisa dikembalikan." : ""), button: "Kembalikan permata", hint: `Masih perlu mengembalikan ${Math.max(0, own().tokens.reduce((a,b) => a+b,0)-10)} permata. Pilih dari persediaanmu.`};
  const ref = draft.ref, card = locate(ref), id = refId(ref, draft.kind);
  if (draft.kind === "noble") return {id, title: `Pilih bangsawan ${ref.slot+1}`, reason: operationReason(ref,"noble"), button: "Pilih bangsawan", hint: "Kamu mendapat 3 prestise dari bangsawan ini."};
  if (draft.kind === "buy") {
    const pay = card ? ArenaInteraction.payment(card, own()) : null;
    return {id, title: `Beli kartu ${card ? `${card.points}★ · bonus ${names[card.bonus]}` : "pilihanmu"}`, reason: operationReason(ref,"buy"), button: "Beli kartu", hint: pay ? "Pembayaran otomatis memakai bonus, permata warna, lalu emas." : "Kartu sudah berubah."};
  }
  return {id, title: ref.source === "deck" ? `Cadangkan kartu tertutup tingkat ${ref.tier+1}` : `Cadangkan kartu ${card ? `${card.points}★ · ${names[card.bonus]}` : "pilihanmu"}`, reason: operationReason(ref,"reserve"), button: "Cadangkan kartu", hint: `${state.bank[5] ? "Kamu juga mendapat 1 emas." : "Emas di bank habis; kamu tetap bisa mencadangkan kartu."} ${ref.source === "deck" ? "Identitas kartu baru terlihat olehmu setelah diambil." : "Kartu ini tetap diketahui pemain lain."}`};
}
function coloredCounts(values, className = "costs") {
  const row = element("span", undefined, className);
  values.forEach((v, i) => { if (v) { const n = element("span", undefined, `cost ${colors[i]}`); n.append(element("i", undefined, "gem-dot"), document.createTextNode(`${v} ${names[i]}`)); row.append(n); } });
  return row;
}
function makeCard(card, ref) {
  if (!card) return element("article", "Slot kosong", "card empty");
  const node = element("button", undefined, "card board-card"); node.type = "button";
  node.dataset.cardKey = ref.source === "market" ? `market-${ref.tier}-${ref.slot}` : `reserve-${ref.slot}`;
  node.setAttribute("aria-label", `${ref.source === "market" ? `Kartu tingkat ${ref.tier+1} posisi ${ref.slot+1}` : `Cadangan ${ref.slot+1}`}, ${card.points} prestise, bonus ${names[card.bonus]}`);
  const pay = ArenaInteraction.payment(card, own());
  if (!pay.missing) node.classList.add("affordable");
  const top = element("span", undefined, "card-top"); top.append(element("span", `${card.points}★`, "card-points"), element("span", `+1 ${names[card.bonus]}`, `bonus ${colors[card.bonus]}`));
  node.append(top, element("span", "Biaya", "card-cost-label"), coloredCounts(card.cost), element("span", !pay.missing ? "✓ Terjangkau · lihat kartu" : `Kurang ${pay.missing} token · lihat kartu`, "card-hint"));
  node.onclick = () => inspect({...ref, cardId: card.id});
  return node;
}
function paymentView(card) {
  const pay = ArenaInteraction.payment(card, own()), fragment = document.createDocumentFragment();
  fragment.append(element("p", `${card.points} prestise · bonus permanen +1 ${names[card.bonus]}`, `detail-value ${colors[card.bonus]}`));
  const table = element("table", undefined, "payment-table");
  const head = element("tr"); ["Warna", "Biaya", "Diskon bonus", "Perlu token"].forEach(t => head.append(element("th", t)));
  const thead = element("thead"); thead.append(head); table.append(thead);
  const body = element("tbody");
  card.cost.forEach((cost, c) => { if (cost) { const row = element("tr"); row.append(element("td", names[c], colors[c]), element("td", String(cost)), element("td", String(pay.discounts[c])), element("td", String(pay.due[c]))); body.append(row); } });
  table.append(body); fragment.append(table);
  fragment.append(element("h3", "Rencana pembayaran"));
  const payment = [...pay.colored, Math.min(pay.gold, own().tokens[5])];
  fragment.append(payment.some(Boolean) ? coloredCounts(payment, "costs payment-coins") : element("p", pay.missing ? "Belum ada tokenmu yang dapat dipakai untuk biaya ini." : "Tanpa token: seluruh biaya tertutup bonus."));
  if (pay.missing) fragment.append(element("p", `Masih kurang ${pay.missing} token setelah bonus dan emas diperhitungkan. Kumpulkan warna pada kolom Perlu token untuk memenuhi kekurangannya.`, "detail-warning"));
  else fragment.append(element("p", "Permatamu cukup untuk pembayaran ini.", "detail-success"));
  return fragment;
}
function inspect(ref) { inspected = ref; updateDetail(); if (inspected && !$("card-dialog").open) $("card-dialog").showModal(); }
function updateDetail() {
  if (!inspected) return;
  const ref = inspected, card = locate(ref), deck = ref.source === "deck", noble = ref.source === "noble";
  if (!deck && (!card || card.id !== ref.cardId)) { inspected = null; $("card-dialog").close(); feedback = "Kartu yang dilihat sudah diambil atau berubah. Pilih kembali dari meja."; return; }
  $("choose-buy").hidden = deck || noble;
  $("choose-reserve").hidden = ref.source === "reserve" || noble;
  $("choose-noble").hidden = !noble || state.phase !== "noble";
  $("detail-kind").textContent = noble ? "PELINDUNG BANGSAWAN" : deck ? "KARTU TERTUTUP" : ref.source === "reserve" ? "CADANGANMU" : `PASAR · TINGKAT ${ref.tier+1}`;
  $("detail-title").textContent = noble ? `Bangsawan ${ref.slot+1} · 3 prestise` : deck ? `Dek tingkat ${ref.tier+1}` : `Kartu ${card.points}★ · bonus ${names[card.bonus]}`;
  if (deck) $("detail-body").replaceChildren(element("div", "◇", "deck-art"), element("p", `${state.deck_counts[ref.tier]} kartu tersisa. Ambil kartu paling atas sebagai cadangan pribadi. Kamu belum dapat melihat identitasnya.`));
  else if (noble) {
    const rows = element("div", undefined, "noble-progress");
    card.requirements.forEach((needed, c) => { if (needed) { const row = element("div", undefined, colors[c]), p = element("progress"); p.max = needed; p.value = own().bonuses[c]; p.setAttribute("aria-label", `Bonus ${names[c]}`); row.append(element("span", `${names[c]}: ${own().bonuses[c]}/${needed}`), p); rows.append(row); } });
    $("detail-body").replaceChildren(element("p", "Syarat dihitung dari bonus permanen kartu, bukan permata yang dipegang."), rows);
  } else $("detail-body").replaceChildren(paymentView(card));
  $("detail-hint").textContent = noble ? "Satu bangsawan per giliran. Jika hanya satu memenuhi syarat, ia diambil otomatis di akhir giliran." : ref.source === "reserve" ? "Kartu ini sudah ada dalam cadanganmu. Pilih untuk dibeli, lalu konfirmasi di meja." : `Cadangan: ${own().reserves.filter(Boolean).length}/3. ${state.bank[5] ? "Mencadangkan memberi 1 emas." : "Bank emas sedang kosong."}`;
  $("choose-buy").onclick = () => pick({kind: "buy", ref: {...ref}});
  $("choose-reserve").onclick = () => pick({kind: "reserve", ref: {...ref}});
  $("choose-noble").onclick = () => pick({kind: "noble", ref: {...ref}});
}
function renderChoices(focusId) {
  if (!state?.started) return;
  const p = own(), counts = draft?.kind === "gems" ? draft.counts : [0,0,0,0,0];
  const focus = focusId || (document.activeElement?.id.startsWith("bank-") ? document.activeElement.id : null);
  $("bank").replaceChildren(...state.bank.map((n, c) => {
    const selected = counts[c] || 0, b = element("button", undefined, `bank-token ${colors[c]}${selected ? " selected" : ""}${!n ? " depleted" : ""}`);
    b.id = `bank-${c}`; b.dataset.bankColor = c;
    b.setAttribute("aria-label", `${names[c]}, tersedia ${n}${selected ? `, dipilih ${selected}` : ""}`); b.setAttribute("aria-pressed", String(selected > 0));
    b.append(element("span", "◆", "token-face"), element("span", names[c], "token-name"), element("strong", String(n), "token-stock"), element("span", selected ? `Dipilih ${selected}` : c === 5 ? "Dari cadangan" : "Klik ambil", "token-caption"));
    b.onclick = () => pickGem(c); return b;
  }));
  $("wallet-total").textContent = `${p.tokens.reduce((a,b) => a+b,0)}/10 token`;
  $("own-score").textContent = `${p.score}★ · ${p.purchased_count} kartu`;
  $("wallet-hint").textContent = state.phase === "return" && state.current_player === state.you ? `Pilih token di bawah untuk dikembalikan. Kelebihan: ${p.tokens.reduce((a,b) => a+b,0)-10}.` : "Bonus kartu adalah diskon permanen. Emas dapat menggantikan warna yang kurang.";
  $("own-gems").closest("section").classList.toggle("returning", state.phase === "return" && state.current_player === state.you);
  $("own-gems").replaceChildren(...p.tokens.map((n,c) => {
    const returning = draft?.kind === "return" && draft.color === c;
    const b = element("button", undefined, `wallet-token ${colors[c]}${returning ? " selected" : ""}${state.phase === "return" && state.current_player === state.you && n ? " returnable" : ""}`); b.dataset.handColor = c;
    b.setAttribute("aria-label", `${names[c]} milikmu: ${n}`); b.append(element("span", names[c]), element("b", String(n)));
    b.onclick = () => pickReturn(c); return b;
  }));
  $("own-bonuses").replaceChildren(element("span", "Bonus permanen:", "muted"), ...p.bonuses.map((n,c) => element("span", `${names[c]} +${n}`, `bonus-chip ${colors[c]}`)));
  document.querySelectorAll("[data-card-key]").forEach(node => { const ref = draft?.ref; const key = ref?.source === "market" ? `market-${ref.tier}-${ref.slot}` : ref?.source === "reserve" ? `reserve-${ref.slot}` : null; node.classList.toggle("selected", node.dataset.cardKey === key); });
  $("turn-controls").hidden = !!state.result;
  const choice = describeDraft(); $("draft-title").textContent = choice.title;
  const items = [];
  if (draft?.kind === "gems") counts.forEach((n,c) => { for (let i=0; i<n; i++) { const chip = element("button", `${names[c]} ×`, `draft-chip ${colors[c]}`); chip.setAttribute("aria-label", `Kurangi satu ${names[c]}`); chip.onclick = () => { draft.counts[c]--; feedback = ""; renderChoices(); }; items.push(chip); } });
  if (draft?.kind === "buy") { const card = locate(draft.ref); if (card) { const pay = ArenaInteraction.payment(card, p); items.push(coloredCounts([...pay.colored, Math.min(pay.gold,p.tokens[5])], "costs draft-payment")); } }
  if (draft?.kind === "reserve" && state.bank[5]) items.push(element("span", "+1 Emas", "draft-chip gold"));
  $("draft-items").replaceChildren(...items);
  $("draft-hint").textContent = feedback || choice.reason || choice.hint;
  $("draft-hint").classList.toggle("needs-attention", !!choice.reason && !!draft);
  $("confirm-turn").textContent = pending ? "Mengirim…" : choice.button;
  $("confirm-turn").disabled = choice.id === null || !!choice.reason;
  $("confirm-turn").dataset.actionId = choice.id === null ? "" : String(choice.id);
  $("clear-draft").disabled = !draft || pending;
  if (focus) $(focus)?.focus({preventScroll: true});
}
function actionLabel(a) {
  let text = a.description || a.label || "";
  if (a.action_id < 25) text = "Ambil " + text.slice(5);
  else if (a.action_id < 30) text = "Ambil dua " + colors[a.action_id - 25];
  else if (a.action_id < 42) text = `Beli kartu tingkat ${Math.floor((a.action_id-30)/4)+1}, posisi ${(a.action_id-30)%4+1}`;
  else if (a.action_id < 45) text = `Beli cadangan ${a.action_id-41}`;
  else if (a.action_id < 57) text = `Cadangkan kartu tingkat ${Math.floor((a.action_id-45)/4)+1}, posisi ${(a.action_id-45)%4+1}`;
  else if (a.action_id < 60) text = `Cadangkan kartu tertutup tingkat ${a.action_id-56}`;
  else if (a.action_id === 60) text = "Lewati giliran";
  else if (a.action_id < 67) text = "Kembalikan " + colors[a.action_id-61];
  else text = `Pilih bangsawan ${a.action_id-66}`;
  colors.forEach((c,i) => { text = text.replaceAll(c,names[i]); }); return text;
}
function render(next) {
  const previous = state; state = next;
  if (previous && (previous.room !== next.room || previous.phase !== next.phase || previous.current_player === next.you && next.current_player !== next.you)) { draft = null; feedback = ""; }
  if (draft?.ref && draft.ref.source !== "deck" && locate(draft.ref)?.id !== draft.ref.cardId) { draft = null; feedback = "Kartu pilihanmu sudah berubah. Pilih kembali dari meja."; }
  document.body.classList.toggle("playing", state.started && !state.result);
  $("room-title").textContent = state.room;
  $("model-info").textContent = `AI: ${state.model.id} · checkpoint ${state.model.sha256.slice(0,12)} · bobot dibekukan`;
  $("lobby").hidden = state.started; $("table").hidden = !state.started;
  $("lobby-hint").textContent = state.human_count === 1 ? "Kamu melawan satu AI. Tandai siap lalu mulai pertandingan." : `Meja ${state.player_count} pemain: ${state.human_count} manusia + 1 AI. Bagikan kode kepada ${state.human_count-1} teman; semua manusia harus tersambung dan siap.`;
  $("seats").replaceChildren(...state.lobby.map(p => { const node = element("div", undefined, "seat"); node.append(element("strong", playerName(p.seat)), element("span", !p.joined ? "Menunggu pemain" : !p.connected ? "Terputus" : p.ready ? "Siap bermain" : "Belum siap")); return node; }));
  $("ready").textContent = state.lobby.find(p => p.seat === state.you).ready ? "Batalkan siap" : "Saya siap";
  $("start").hidden = state.owner !== state.you; $("start").disabled = !state.lobby.every(p => p.joined && p.connected && p.ready);
  if (!state.started) return;
  $("turn-banner").textContent = state.result ? "Pertandingan selesai" : state.ai_failure ? "AI mengalami kegagalan; pertandingan dijeda dan dikecualikan dari evaluasi." : state.paused ? "Dijeda — menunggu semua pemain tersambung kembali." : `Ronde ${state.round}${state.final_round ? " · RONDE TERAKHIR" : ""} · ${playerName(state.current_player)}${state.phase === "return" ? " · kembalikan permata hingga total 10" : state.phase === "noble" ? " · pilih satu bangsawan" : " · giliran utama"}`;
  $("nobles").replaceChildren(...state.nobles.slice(0,state.player_count+1).map((n,i) => { const node = element(n ? "button" : "article", undefined, `noble${n && legal(67+i) ? " eligible" : ""}`); node.dataset.nobleSlot = i; node.append(element("b", n ? `3★ · #${i+1}` : "Diambil")); if (n) { node.append(coloredCounts(n.requirements)); node.onclick = () => inspect({source:"noble", slot:i, cardId:n.id}); node.setAttribute("aria-label", `Lihat bangsawan ${i+1}`); } return node; }));
  $("market").replaceChildren(...state.visible.map((row,t) => { const node = element("div", undefined, "tier"), title = element("div", undefined, "tier-label"), deck = element("button", undefined, "deck-stack"); deck.dataset.deckTier = t; deck.setAttribute("aria-label", `Lihat dek tertutup tingkat ${t+1}`); deck.append(element("span", `Tingkat ${t+1}`), element("span", "◇", "deck-symbol"), element("b", String(state.deck_counts[t])), element("span", "kartu tertutup")); deck.onclick = () => inspect({source:"deck", tier:t}); title.append(deck); node.append(title,...row.map((c,s) => makeCard(c,{source:"market",tier:t,slot:s}))); return node; }));
  $("reserves").replaceChildren(...own().reserves.map((card,i) => makeCard(card,{source:"reserve",slot:i})));
  $("players").replaceChildren(...state.players.map(p => {
    const node = element("article", undefined, `player${state.current_player === p.seat && !state.result ? " current" : ""}`), head = element("div", undefined, "player-head");
    head.append(element("span", playerName(p.seat)), element("strong", `${p.score}★`)); const gems = element("div", undefined, "gems"); p.tokens.forEach((v,i) => gems.append(element("span", `${names[i]} ${v}`, colors[i])));
    node.append(head,gems,element("p", `Bonus: ${p.bonuses.map((v,i) => `${names[i]} ${v}`).join(" · ")}`,"muted"),element("p",`${p.purchased_count} kartu · ${p.reserves.filter(Boolean).length}/3 cadangan · ${p.nobles.length} bangsawan`,"muted"));
    const known = p.reserves.filter(c => c && !c.hidden); if (p.seat !== state.you && known.length) node.append(element("p", "Cadangan publik: " + known.map(c => `${c.points}★ ${names[c.bonus]} (${c.cost.map((v,i) => v ? `${names[i]} ${v}` : "").filter(Boolean).join(", ")})`).join("; "),"muted")); return node;
  }));
  $("log").replaceChildren(...state.log.filter(e => e.description).slice(-15).reverse().map(e => element("li",`${playerName(e.seat)}: ${actionLabel(e)}`)));
  $("result").hidden = !state.result;
  if (state.result) { const r = state.result, block = $("result"); block.replaceChildren(element("h2",r.truncated ? "Batas ronde tercapai — tanpa pemenang" : `Pemenang: ${r.winners.map(playerName).join(" & ")}`)); state.players.slice().sort((a,b) => r.ranks[a.seat]-r.ranks[b.seat]).forEach(p => block.append(element("p",`Peringkat ${r.ranks[p.seat]} · ${playerName(p.seat)} · ${p.score} prestise · ${p.purchased_count} kartu`))); block.append(element("p",`Rekaman anonim tersimpan. ID pertandingan: ${state.match_id}`,"muted")); }
  if ($("card-dialog").open) updateDetail();
  renderChoices();
  if (previous && previous.phase !== state.phase && state.current_player === state.you && !state.result) {
    if (state.phase === "return") $("own-gems").scrollIntoView({block:"center"});
    if (state.phase === "noble") $("nobles").scrollIntoView({block:"center"});
  }
}
if (credentials) connect();
