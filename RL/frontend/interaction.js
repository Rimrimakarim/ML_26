"use strict";
// Board intentions are translated to the existing 72-action protocol only at confirmation.
const ArenaInteraction = (() => {
  const takes = [];
  for (let a = 0; a < 5; a++) for (let b = a + 1; b < 5; b++) for (let c = b + 1; c < 5; c++) takes.push([a, b, c]);
  for (let a = 0; a < 5; a++) for (let b = a + 1; b < 5; b++) takes.push([a, b]);
  for (let a = 0; a < 5; a++) takes.push([a]);

  function tokenAction(counts) {
    const total = counts.reduce((a, b) => a + b, 0);
    const double = counts.findIndex(n => n === 2);
    if (total === 2 && double >= 0) return 25 + double;
    if (!total || counts.some(n => n > 1)) return null;
    const picked = counts.flatMap((n, c) => n ? [c] : []);
    const index = takes.findIndex(group => group.length === picked.length && group.every((c, i) => c === picked[i]));
    return index < 0 ? null : index;
  }

  function payment(card, player) {
    const discounts = card.cost.map((n, c) => Math.min(n, player.bonuses[c]));
    const due = card.cost.map((n, c) => n - discounts[c]);
    const colored = due.map((n, c) => Math.min(n, player.tokens[c]));
    const gold = due.reduce((sum, n, c) => sum + n - colored[c], 0);
    return {discounts, due, colored, gold, missing: Math.max(0, gold - player.tokens[5])};
  }

  function tokenReason(counts, bank, names) {
    const total = counts.reduce((a, b) => a + b, 0);
    if (!total) return "Klik permata di bank untuk mulai memilih.";
    for (let c = 0; c < 5; c++) if (counts[c] > bank[c]) return `${names[c]} tersisa ${bank[c]}; kurangi pilihanmu.`;
    const selected = counts.filter(n => n > 0);
    if (selected.some(n => n > 2) || total > 3 || (selected.includes(2) && total !== 2)) return "Pilih 3 warna berbeda, atau tepat 2 permata dengan warna yang sama.";
    const double = counts.findIndex(n => n === 2);
    if (double >= 0 && bank[double] < 4) return `Untuk mengambil 2 ${names[double]}, bank harus memiliki minimal 4. Sekarang ada ${bank[double]}.`;
    if (double < 0 && bank.slice(0, 5).filter(n => n > 0).length >= 3 && total < 3) return `Tambahkan ${3 - total} warna berbeda lagi, atau pilih 2 permata dengan warna yang sama.`;
    return "";
  }

  return {takes, tokenAction, tokenReason, payment};
})();
