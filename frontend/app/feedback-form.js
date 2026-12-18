// Visitor feedback on an estimate: rating + comment + optional contact → POST /api/feedback (server mails the owner).
// The estimate's inputs (city, district, type, area, value) go with it; the recipient is a server secret, never in the page.
import { h } from "../shared/ui/dom.js";
import { t, current as lang } from "../shared/ui/i18n.js";
import { modal, toast } from "../shared/ui/feedback.js";
import { button, chips, field } from "../shared/ui/controls.js";
import { request } from "./api.js";

const RATINGS = ["accurate", "too_high", "too_low", "other"];

/** ctx = { city, district, property_type, area, area_unit, prediction, currency, model, lat, lon }; cityName = display name (from cities.js). */
export function openFeedback(ctx, cityName) {
  const opened = Date.now();
  let rating = null;
  const ratingField = field({ id: "fb-rating", label: t("fb.question"),
    control: chips(RATINGS.map((r) => ({ value: r, label: t(`fb.rating.${r}`) })), { label: t("fb.question"), onChange: (v) => { rating = v; ratingField.setError(""); } }) });
  const comment = h("textarea", { class: "th-input th-textarea", id: "fb-comment", rows: 4, maxlength: 1000, placeholder: t("fb.commentHint") });
  const contact = h("input", { class: "th-input", id: "fb-contact", type: "text", maxlength: 120, autocomplete: "email", placeholder: t("fb.contactHint") });
  // Honeypot: off-screen, not focusable, not announced; people leave it empty.
  const trap = h("input", { type: "text", name: "website", tabindex: "-1", autocomplete: "off", "aria-hidden": "true", class: "th-fb-trap" });
  const body = h("form", { class: "th-stack th-fb", onsubmit: (e) => { e.preventDefault(); submit(); } },
    h("p", { class: "th-muted th-sm" }, t("fb.intro", { city: cityName })),
    ratingField,
    field({ id: "fb-comment", label: t("fb.comment"), control: comment }),
    field({ id: "fb-contact", label: t("fb.contact"), control: contact, help: t("fb.contactHelp") }),
    trap);
  const send = button(t("fb.send"), { variant: "primary", onclick: () => submit() });
  const d = modal({ title: t("fb.title"), body, actions: [button(t("close"), { variant: "ghost", onclick: () => d.close() }), send] });

  async function submit() {
    if (!rating) { ratingField.setError(t("fb.pickRating")); return; }
    send.setBusy(true);
    try {
      await request("/api/feedback", { method: "POST", body: {
        city: ctx.city, rating, comment: comment.value.trim(), contact: contact.value.trim(), lang: lang(),
        context: ctx, website: trap.value, elapsed_ms: Date.now() - opened } });
      d.close();
      toast(t("fb.thanks"));
    } catch (err) {
      toast(t(err.status === 429 ? "fb.tooMany" : "fb.failed"), { kind: "warning" });
    } finally { send.setBusy(false); }
  }
  return d;
}
