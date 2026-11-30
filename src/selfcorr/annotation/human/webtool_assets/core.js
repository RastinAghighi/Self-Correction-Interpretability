/* Self-correction annotation tool: core logic (Stage 5C, D-121).
 * UMD module, no dependencies: loaded by tool.html in the browser and by Node in the automated tests.
 * The rules object is generated from the Python contracts (annotation/human/webtool.py: rules_payload), so the
 * browser checks follow the same taxonomy and relation rules. The Python importer remains the authority: every
 * exported response is validated again against the full contracts on import.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) { module.exports = factory(); }
  else { root.AnnotCore = factory(); }
}(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  var ID_RE = /^[a-z][a-z0-9_]{0,63}$/;

  function occurrences(hay, needle) {
    var out = [], k = hay.indexOf(needle);
    while (needle && k !== -1) { out.push(k); k = hay.indexOf(needle, k + 1); }
    return out;
  }

  /* Exact quote for a selection inside one segment: {segment, quote, occurrence}. */
  function quoteFromSelection(segments, segmentId, start, end) {
    var seg = segments[segmentId];
    if (!seg) { throw new Error("unknown segment " + segmentId); }
    if (!(start >= 0 && end > start && end <= seg.text.length)) { throw new Error("empty or invalid selection"); }
    var quote = seg.text.slice(start, end);
    var pos = occurrences(seg.text, quote);
    var occ = pos.indexOf(start);
    return { segment: segmentId, quote: quote, occurrence: pos.length > 1 ? occ : null };
  }

  function validate(task, output, rules, flags) {
    var errs = [], warns = [];
    function err(m) { errs.push(m); }
    if (!output || typeof output !== "object") { return { errors: ["no response"], warnings: [] }; }
    if (output.rubric_version !== task.rubric_version) { err("rubric_version must be " + task.rubric_version); }
    var events = output.events || [], rels = output.relations || [];
    if (output.abstain) {
      if (!output.abstain.reason || !String(output.abstain.reason).trim()) { err("an abstention needs a reason"); }
      if (events.length || rels.length) { err("an abstention carries no events or relations"); }
      return { errors: errs, warnings: warns };
    }
    var byId = {};
    events.forEach(function (e) {
      if (!ID_RE.test(e.id || "")) { err("event id '" + e.id + "' must match " + ID_RE); }
      if (byId[e.id]) { err("duplicate event id " + e.id); }
      byId[e.id] = e;
      if (rules.kinds.indexOf(e.kind) < 0) { err(e.id + ": unknown kind " + e.kind); return; }
      var validity = rules.validity_kinds.indexOf(e.kind) >= 0;
      if (validity !== (e.commitment !== null && e.commitment !== undefined)) {
        err(e.id + ": commitment is required for validity events and only for them");
      }
      var ev = e.evidence || [];
      if (e.kind === "not_applicable" && ev.length) { err(e.id + ": not_applicable carries no evidence"); }
      if (!ev.length && rules.evidence_optional.indexOf(e.kind) < 0) { err(e.id + ": needs at least one quote"); }
      ev.concat(e.onset_from ? [e.onset_from] : []).forEach(function (q, i) {
        var seg = task.segments[q.segment];
        if (!seg) { err(e.id + ": quote " + i + " names unknown segment " + q.segment); return; }
        if (!q.quote) { err(e.id + ": empty quote"); return; }
        var pos = occurrences(seg.text, q.quote);
        if (!pos.length) { err(e.id + ": quote not found verbatim in segment " + q.segment + ": " + JSON.stringify(q.quote)); }
        else if (q.occurrence === null || q.occurrence === undefined) {
          if (pos.length > 1) { err(e.id + ": quote occurs " + pos.length + " times in segment " + q.segment + "; set its occurrence"); }
        } else if (q.occurrence >= pos.length) { err(e.id + ": occurrence " + q.occurrence + " does not exist"); }
      });
      if (e.confirmed_by !== null && e.confirmed_by !== undefined && e.confirmed_by >= ev.length) {
        err(e.id + ": confirmed_by points to a missing quote");
      }
    });
    var seen = {}, out = {}, inc = {};
    rels.forEach(function (r) {
      var key = r.source + "|" + r.target + "|" + r.kind;
      if (seen[key]) { err("duplicate relation " + key); }
      seen[key] = true;
      if (r.source === r.target) { err("self-relation on " + r.source); return; }
      var s = byId[r.source], t = byId[r.target], rule = rules.relation_rules[r.kind];
      if (!s || !t) { err("relation " + key + " names an unknown event"); return; }
      if (!rule) { err("unknown relation kind " + r.kind); return; }
      if (rule.sources.indexOf(s.kind) < 0 || rule.targets.indexOf(t.kind) < 0) {
        err("impossible relation: " + s.kind + " --" + r.kind + "--> " + t.kind);
      }
      (out[r.source + "|" + r.kind] = out[r.source + "|" + r.kind] || []).push(t);
      (inc[r.target + "|" + r.kind] = inc[r.target + "|" + r.kind] || []).push(s);
    });
    events.forEach(function (e) {
      (rules.required_relations[e.kind] || []).forEach(function (k) {
        if (!(out[e.id + "|" + k] || []).length) { err(e.id + ": " + e.kind + " requires a '" + k + "' relation"); }
      });
      if (rules.terminal_unresolved.indexOf(e.kind) >= 0 && (out[e.id + "|realized_by"] || []).length) {
        err(e.id + ": " + e.kind + " cannot be realised by a correction attempt");
      }
      if (e.kind === "censored") { warns.push(e.id + ": 'censored' is valid only if the trace was cut off"); }
      if (rules.error_kinds.indexOf(e.kind) >= 0) {
        var outcomes = (inc[e.id + "|outcome_of"] || []).map(function (o) { return o.kind; });
        if (e.commitment === "committed" && !outcomes.length) { err(e.id + ": every committed error needs an outcome"); }
        var term = outcomes.filter(function (k) { return rules.terminal_unresolved.indexOf(k) >= 0; });
        if (term.length > 1) { err(e.id + ": contradictory terminal outcomes"); }
        if (term.length && outcomes.some(function (k) { return rules.success_kinds.indexOf(k) >= 0; })) {
          err(e.id + ": cannot be both " + term[0] + " and successfully repaired");
        }
      }
    });
    // depends_on cycles
    var graph = {};
    rels.forEach(function (r) { if (r.kind === "depends_on") { (graph[r.source] = graph[r.source] || []).push(r.target); } });
    var state = {};
    function visit(n) {
      state[n] = 1;
      (graph[n] || []).forEach(function (m) {
        if (state[m] === 1) { err("cyclic depends_on through " + n + " and " + m); }
        else if (!state[m]) { visit(m); }
      });
      state[n] = 2;
    }
    Object.keys(graph).forEach(function (n) { if (!state[n]) { visit(n); } });
    (flags || []).forEach(function (f) { if (!byId[f.event_id]) { err("flag for unknown event " + f.event_id); } });
    return { errors: errs, warnings: warns };
  }

  function nextEventId(events, prefix) {
    var used = {}, i = 1;
    events.forEach(function (e) { used[e.id] = true; });
    while (used[(prefix || "e") + i]) { i++; }
    return (prefix || "e") + i;
  }

  function buildResponse(task, participantId, state, timing) {
    return {
      task_id: task.task_id, participant_id: participantId, rubric_version: task.rubric_version,
      started_at: timing.started_at || null, submitted_at: timing.submitted_at,
      active_seconds: timing.active_seconds === undefined ? null : timing.active_seconds,
      output: state.abstain ? { rubric_version: task.rubric_version, abstain: { reason: state.abstain_reason },
                                events: [], relations: [] }
                            : { rubric_version: task.rubric_version, abstain: null, events: state.events,
                                relations: state.relations },
      event_flags: state.abstain ? [] : (state.flags || []), comments: state.comments || "", interface: "native_json"
    };
  }

  return { occurrences: occurrences, quoteFromSelection: quoteFromSelection, validate: validate,
           nextEventId: nextEventId, buildResponse: buildResponse };
}));
