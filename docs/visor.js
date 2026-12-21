/* Shared showcase helpers: keyboard shortcuts and comparison deltas. */
(function (global) {
  function isTypingTarget(target) {
    if (!target || target === document.body) return false;
    const tag = (target.tagName || "").toLowerCase();
    return tag === "input" || tag === "select" || tag === "textarea" || target.isContentEditable;
  }

  function bindKeys(handlers) {
    window.addEventListener("keydown", (event) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
      if (isTypingTarget(event.target) && event.key !== "Escape") return;
      const handler = handlers[event.key] || handlers[event.key.toLowerCase()];
      if (!handler) return;
      event.preventDefault();
      handler(event);
    });
  }

  function signed(value, digits) {
    const n = Number(value) || 0;
    const text = n.toFixed(digits);
    return n > 0 ? "+" + text : text;
  }

  function renderDelta(el, left, right) {
    if (!el) return;
    const dGoal = (left.enMeta || 0) - (right.enMeta || 0);
    const dCol = (left.colisiones || 0) - (right.colisiones || 0);
    const dPaso = (left.paso || 0) - (right.paso || 0);
    el.innerHTML =
      "<span>Δ en meta <b>" + signed(dGoal, 0) + "</b></span>" +
      "<span>Δ colisiones <b>" + signed(dCol, 0) + "</b></span>" +
      "<span>Δ paso <b>" + signed(dPaso, 0) + "</b></span>" +
      "<span>izquierda − derecha, mismo instante</span>";
  }

  global.Visor = { bindKeys, renderDelta, isTypingTarget };
})(window);
