from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter
from pathlib import Path

from .schema import ByteTokenizer, write_jsonl_zst


FIRST_NAMES = [
    "Mira", "Jonah", "Leila", "Owen", "Nadia", "Iris", "Tomas", "Rhea", "Sana", "Eli", "Pavel", "Noor",
    "Marta", "Hugo", "Selim", "Ava", "Kian", "Dara", "Lina", "Rafi", "Soren", "Imani", "Yara", "Felix",
    "Amira", "Theo", "Nora", "Jules", "Ronan", "Alma", "Tariq", "Mina", "Elio", "Bruna", "Klara", "Viktor",
    "Samir", "Luca", "Ines", "Malik", "Talia", "Hana", "Omar", "Rina", "Emre", "Ari", "Mila", "Karim",
    "Zara", "Niko", "Sia", "Yusuf", "Dina", "Ruben", "Layla", "Arun", "Sofia", "Mateo", "Nina", "Ilan",
]

LAST_TOKENS = [
    "Alden", "Baird", "Corvin", "Dastan", "Ellory", "Farrow", "Gable", "Holt", "Ivers", "Jarrow",
    "Kestrel", "Lennox", "Marlow", "Novak", "Ortega", "Pryce", "Quill", "Roux", "Sable", "Tallis",
    "Ulric", "Voss", "Wren", "Yarden", "Zoric", "Benn", "Caldor", "Duvall", "Escher", "Fenix",
    "Graves", "Harrow", "Ivory", "Jansen", "Kovac", "Larkin", "Mendez", "Nadir", "Olsen", "Parker",
]

NAMES = [f"{f} {l}" for f in FIRST_NAMES for l in LAST_TOKENS]

SETTINGS = [
    "river district", "old observatory", "harbor quarter", "city archive", "mountain pass", "glass conservatory",
    "rail terminal", "winter market", "university cloister", "southern embassy", "north workshop", "island tribunal",
    "central signal house", "stone amphitheater", "eastern dry dock", "registry annex", "orchard border post", "canal lock",
    "northern warehouse", "bridge control room", "port customs hall", "legal records chamber", "midtown depot", "night exchange",
    "civic hearing room", "telegraph station", "seaward checkpoint", "highland relay", "cathedral square", "medical outpost",
    "dockside tribunal", "lighthouse office", "freight exchange", "currency clearing house", "coastal archive", "hilltop command",
    "signal pier", "transit forecourt", "redistrict office", "atlas room", "ordination hall", "engineering desk",
]

ATTR_VALUES = {
    "codename": ["harbor-lantern", "cinder-map", "silver-docket", "juniper-seal", "iron-thread", "amber-vault"],
    "pledge": ["route-seven", "quiet-transit", "northern-aid", "safe-ledger", "archive-oath", "harbor-truce"],
    "clearance": ["tier-azure", "tier-ember", "tier-cobalt", "tier-jade", "tier-ivory", "tier-onyx"],
    "rendezvous": ["dock-nine", "tower-west", "hall-three", "bridge-east", "gate-c", "yard-eight"],
    "fallback_channel": [
        "line-cedar", "line-amber", "line-ocean", "line-iron", "line-slate", "line-violet", "line-north", "line-seaward",
        "line-garnet", "line-lime", "line-raven", "line-lotus",
    ],
    "verification_phrase": [
        "quiet-ember", "salt-compass", "steel-orchid", "winter-cinder", "hollow-signal", "paper-river", "north-citadel",
        "silver-breakwater", "stable-cedar", "marble-falcon", "red-lantern", "shoreline-accord",
    ],
    "custody_node": [
        "node-a7", "node-b4", "node-c2", "node-d9", "node-e6", "node-f1", "node-g8", "node-h3", "node-i5", "node-j0",
        "node-k7", "node-l2",
    ],
    "authority_route": [
        "route-alpha", "route-bravo", "route-charlie", "route-delta", "route-echo", "route-foxtrot", "route-gamma",
        "route-harbor", "route-ivory", "route-kappa", "route-lumen", "route-meridian",
    ],
    "ledger_key": [
        "key-arc-11", "key-bay-14", "key-crown-08", "key-drift-19", "key-ember-07", "key-flint-03", "key-gale-21",
        "key-hollow-12", "key-iris-05", "key-jade-16", "key-kite-09", "key-lattice-18",
    ],
    "handoff_window": [
        "window-early", "window-late", "window-night", "window-dawn", "window-midday", "window-dusk", "window-tide",
        "window-frost", "window-amber", "window-ivy", "window-ridge", "window-stable",
    ],
}

CONNECTORS = [
    "By dusk", "After midnight", "At first light", "Before the rain returned", "Near closing time", "Without warning",
    "Later that week", "In the second briefing", "During the final review", "By the time the hearing opened",
    "After the first recess", "Once the corridor cleared", "At the edge of morning", "After a short adjournment",
    "As the docket advanced", "When the signal changed", "Before the final transfer", "At the close of testimony",
    "During the overnight watch", "As the convoy returned", "When customs reopened", "At the noon checkpoint",
    "Following the audit call", "As clerks rotated", "Under emergency protocol", "At dawn inspection",
    "When the manifest arrived", "During route confirmation", "Before courier handoff", "At signature review",
]

DISTRACTOR_VERBS = [
    "catalogued", "examined", "sketched", "debated", "repaired", "mapped", "assembled", "drafted", "cross-checked",
    "traced", "inspected", "verified", "translated", "logged", "rearranged", "archived", "reviewed", "coordinated",
]

DISTRACTOR_NOUNS = [
    "ledger", "signal", "map", "parcel", "ordinance", "notice", "schedule", "voucher", "crate", "transcript",
    "docket", "manifest", "appendix", "seal", "routing-note", "counter-sign", "memo", "annex", "receipt", "protocol",
]

DISTRACTOR_OBJECTS = [
    "timing", "jurisdiction", "vendor delays", "route safety", "weather shifts", "signature order", "funding windows",
    "inspection queues", "handoff discipline", "archive rotation", "dock access", "handover protocol", "witness ordering",
]

DISTRACTOR_ADJECTIVES = [
    "narrow", "late", "faded", "noisy", "precise", "tentative", "urgent", "muted", "layered", "uncertain", "measured",
    "procedural", "broken", "careful", "unsettled", "steady", "civil", "formal", "incremental", "delayed",
]

DISTRACTOR_ROLES = [
    "auditors", "clerks", "liaisons", "couriers", "technicians", "scribes", "marshals", "observers", "dispatchers", "reviewers",
]

ESTABLISH_VERBS = ["declared", "promised", "recorded", "confirmed", "announced", "formalized", "endorsed", "filed"]
UPDATE_VERBS = ["revised", "amended", "replaced", "updated", "renegotiated", "corrected", "reissued"]
USE_VERBS = ["repeated", "invoked", "cited", "restated", "quoted", "produced", "submitted", "confirmed"]
BRIDGE_VERBS = ["reviewed", "rechecked", "rehearsed", "recited"]


def _cfg(cfg: dict, key: str, default):
    return cfg.get(key, default)


def _to_base36(n: int) -> str:
    if n <= 0:
        return "0"
    chars = "0123456789abcdefghijklmnoqrstuwxyzAB"
    out: list[str] = []
    x = n
    while x > 0:
        x, r = divmod(x, 36)
        out.append(chars[r])
    return "".join(reversed(out))


def _build_annex_tags(doc_id: int, arc_i: int, n: int = 4) -> list[str]:
    tags: list[str] = []
    for j in range(n):
        raw = (doc_id + 1) * 104729 + (arc_i + 1) * 9176 + (j + 1) * 389
        tags.append(f"annextag-{_to_base36(raw)}")
    return tags


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\-']+", text.lower())


def _blocks_from_tokens(input_ids: list[int], block_size: int) -> list[dict]:
    return [
        {"block_id": i, "start": s, "end": min(s + block_size, len(input_ids))}
        for i, s in enumerate(range(0, len(input_ids), block_size))
    ]


def _append_sentence(parts: list[str], sentence: str) -> tuple[int, int, int]:
    if not parts:
        start = 0
        parts.append(sentence)
        end = len(sentence)
        return start, end, 0
    start = sum(len(p) for p in parts) + len(parts)
    parts.append(sentence)
    end = start + len(sentence)
    return start, end, 1


def _render_establish(entity: str, attr: str, value: str, setting: str, rng: random.Random) -> tuple[str, str, str]:
    template_id = rng.choice([
        "establish_1", "establish_2", "establish_3", "establish_4", "establish_5", "establish_6", "establish_7", "establish_8",
    ])
    verb = rng.choice(ESTABLISH_VERBS)
    lead = rng.choice(CONNECTORS)
    if template_id == "establish_1":
        sent = f"{lead}, {entity} {verb} the {attr} as {value} while the team assembled near the {setting}."
    elif template_id == "establish_2":
        sent = f"In the {setting}, {entity} {verb} that the agreed {attr} would remain {value} for the remainder of the operation."
    elif template_id == "establish_3":
        sent = f"The clerk in the {setting} wrote down {entity}'s {attr}: {value}, and everyone signed beside it."
    elif template_id == "establish_4":
        sent = f"{entity} {verb} a formal note in the {setting}, fixing the {attr} to {value} before any movement began."
    elif template_id == "establish_5":
        sent = f"At the first briefing in the {setting}, {entity} placed one condition on record: {attr} equals {value}."
    elif template_id == "establish_6":
        sent = f"A notarized line from the {setting} stated that {entity} held {attr} under the label {value}."
    elif template_id == "establish_7":
        sent = f"When proceedings opened at the {setting}, {entity} {verb} the initial {attr} entry as {value}."
    else:
        sent = f"The opening dispatch from the {setting} linked {entity} to {attr} {value}, and no one objected."
    return sent, template_id, verb


def _render_update(entity: str, attr: str, value: str, setting: str, rng: random.Random) -> tuple[str, str, str]:
    template_id = rng.choice(["update_1", "update_2", "update_3", "update_4", "update_5", "update_6"])
    verb = rng.choice(UPDATE_VERBS)
    if template_id == "update_1":
        sent = f"Following a procedural challenge, {entity} {verb} the {attr} entry to {value} at the {setting}."
    elif template_id == "update_2":
        sent = f"A sealed addendum from the {setting} {verb} {entity}'s {attr}, replacing the earlier mark with {value}."
    elif template_id == "update_3":
        sent = f"At review, {entity} {verb} the docket so the operative {attr} now read {value}."
    elif template_id == "update_4":
        sent = f"The panel accepted one amendment: for {entity}, the controlling {attr} shifted to {value}."
    elif template_id == "update_5":
        sent = f"After cross-examination, {entity} {verb} the recorded {attr}, and the ledger was corrected to {value}."
    else:
        sent = f"A midnight correction from the {setting} {verb} {entity}'s standing {attr} to {value}."
    return sent, template_id, verb


def _render_use(entity: str, attr: str, value: str, setting: str, rng: random.Random) -> tuple[str, str, str]:
    template_id = rng.choice(["use_1", "use_2", "use_3", "use_4", "use_5", "use_6", "use_7", "use_8"])
    verb = rng.choice(USE_VERBS)
    if template_id == "use_1":
        sent = f"Hours later, when the tribunal in the {setting} reopened the file, {entity} {verb} the {attr}: {value}."
    elif template_id == "use_2":
        sent = f"At the final checkpoint by the {setting}, the guard requested {entity}'s {attr}, and the answer came back {value}."
    elif template_id == "use_3":
        sent = f"When the sealed query arrived, {entity} {verb} only one operative {attr}, namely {value}."
    elif template_id == "use_4":
        sent = f"During closing statements in the {setting}, {entity} {verb} the binding {attr} as {value}."
    elif template_id == "use_5":
        sent = f"At the handoff, auditors asked for the active {attr}; {entity} {verb} {value} without hesitation."
    elif template_id == "use_6":
        sent = f"Once the delayed packet was authenticated, {entity} {verb} that the current {attr} remained {value}."
    elif template_id == "use_7":
        sent = f"By the end of the route, the supervising clerk checked {entity}'s {attr}, and {entity} {verb} {value}."
    else:
        sent = f"At disposition, the record keeper prompted for {entity}'s {attr}; the spoken value was {value}."
    return sent, template_id, verb


def _render_bridge(entity: str, attr: str, value: str, setting: str, include_value: bool, rng: random.Random) -> tuple[str, str, str]:
    template_id = rng.choice(["bridge_1", "bridge_2", "bridge_3", "bridge_4"])
    verb = rng.choice(BRIDGE_VERBS)
    if include_value:
        if template_id == "bridge_1":
            sent = f"Just before the final exchange at the {setting}, {entity} {verb} that the active {attr} was still {value}."
        elif template_id == "bridge_2":
            sent = f"In a low voice near the {setting}, a clerk {verb} {entity}'s {attr} as {value} before the file was reopened."
        elif template_id == "bridge_3":
            sent = f"Ahead of the response, the room briefly {verb} one operative fact: {entity}'s {attr} remained {value}."
        else:
            sent = f"Moments before the query, the standing note was {verb} once more, linking {entity} to {attr} {value}."
    else:
        if template_id == "bridge_1":
            sent = f"Just before the final exchange at the {setting}, {entity} {verb} the filing order and waited for the record to reopen."
        elif template_id == "bridge_2":
            sent = f"In a low voice near the {setting}, a clerk {verb} the docket sequence before the file was reopened."
        elif template_id == "bridge_3":
            sent = f"Ahead of the response, the room briefly {verb} procedural timing and the order of signatures."
        else:
            sent = f"Moments before the query, the standing note was {verb} once more for format and routing accuracy."
    return sent, template_id, verb


def _render_distractor(cast: list[str], settings: list[str], forbidden_terms: set[str], rng: random.Random) -> tuple[str, str, str]:
    template_id = rng.choice([
        "distractor_1", "distractor_2", "distractor_3", "distractor_4", "distractor_5", "distractor_6", "distractor_7", "distractor_8",
        "distractor_9", "distractor_10", "distractor_11", "distractor_12",
    ])
    verb = rng.choice(DISTRACTOR_VERBS)
    e1 = rng.choice(cast)
    e2 = rng.choice([x for x in cast if x != e1])
    place = rng.choice(settings)
    noun = rng.choice(DISTRACTOR_NOUNS)
    obj = rng.choice(DISTRACTOR_OBJECTS)
    adj = rng.choice(DISTRACTOR_ADJECTIVES)
    role = rng.choice(DISTRACTOR_ROLES)
    if template_id in {"distractor_1", "distractor_2", "distractor_3", "distractor_4"}:
        sent = f"{e1} and {e2} {verb} the {adj} {noun} near the {place}, then argued over {obj} instead of conclusions."
    elif template_id in {"distractor_5", "distractor_6", "distractor_7", "distractor_8"}:
        sent = f"In the {place}, {e1} {verb} witness notes while {e2} reconstructed a {adj} route from broken reports."
    else:
        sent = f"A side committee of {role} at the {place} {verb} procedural drafts, and {e1} postponed one {adj} decision until morning."
    low = sent.lower()
    for term in forbidden_terms:
        if term and term in low:
            sent = sent.replace(term, "masked-term")
    return sent, template_id, verb


def _render_contradiction(entity: str, attr: str, true_value: str, wrong_value: str, setting: str, rng: random.Random) -> tuple[str, str, str]:
    template_id = rng.choice(["contradiction_1", "contradiction_2", "contradiction_3", "contradiction_4"])
    verb = "contested"
    if template_id == "contradiction_1":
        sent = f"A witness from the {setting} contested the log, claiming {entity}'s {attr} was {wrong_value}, which contradicted the official record."
    elif template_id == "contradiction_2":
        sent = f"In testimony, an observer insisted that {entity} used {wrong_value} for {attr}, directly conflicting with prior filings."
    elif template_id == "contradiction_3":
        sent = f"An unsigned memo alleged {entity} held {attr} as {wrong_value}; investigators flagged the statement as inconsistent."
    else:
        sent = f"At the {setting}, a late report swapped {entity}'s {attr} to {wrong_value}, a contradiction to the accepted line {true_value}."
    return sent, template_id, verb


def _lexical_refresh_within_window(text: str, value: str, use_token_index: int, k: int, tokenizer: ByteTokenizer) -> bool:
    ids = tokenizer.encode(text)
    lo = max(0, use_token_index - int(k))
    window = tokenizer.decode(ids[lo:use_token_index]).lower()
    words = set(_tokenize_words(window))
    return value.lower() in words


def _entropy(counter: Counter[str]) -> float:
    n = sum(counter.values())
    if n <= 0:
        return 0.0
    ent = 0.0
    for v in counter.values():
        p = v / n
        ent -= p * math.log(p + 1e-12, 2)
    return float(ent)


def generate_naturalistic_controlled_source(cfg: dict) -> list[dict]:
    seed = int(_cfg(cfg, "seed", 2026))
    num_docs = int(_cfg(cfg, "num_docs", 512))
    doc_id_offset = int(_cfg(cfg, "doc_id_offset", 0))
    block_size = int(_cfg(cfg, "block_size", 64))
    local_window_k = int(_cfg(cfg, "local_window_k", 512))
    min_distractor_events = int(_cfg(cfg, "min_distractor_events", 8))
    max_distractor_events = int(_cfg(cfg, "max_distractor_events", 18))
    contradiction_rate = float(_cfg(cfg, "contradiction_rate", 0.12))
    updates_per_doc = int(_cfg(cfg, "updates_per_doc", 2))
    arcs_per_doc = int(_cfg(cfg, "arcs_per_doc", 6))
    n_entities = int(_cfg(cfg, "num_entities", 8))
    refresh_within_k_rate = float(_cfg(cfg, "refresh_within_k_rate", 0.0))

    tokenizer = ByteTokenizer()
    out: list[dict] = []

    all_attrs = list(ATTR_VALUES)
    for doc_id in range(num_docs):
        global_doc_id = doc_id + doc_id_offset
        rng = random.Random(seed + doc_id * 9973)
        cast = rng.sample(NAMES, k=min(n_entities, len(NAMES)))
        settings = rng.sample(SETTINGS, k=min(4, len(SETTINGS)))

        parts: list[str] = []
        events_meta: list[dict] = []
        contradictions: list[dict] = []
        tuples: list[dict] = []
        dependency_edges: list[dict] = []
        scene_events: list[tuple[int, int]] = []

        last_mention_by_entity: dict[str, int] = {}
        state: dict[tuple[str, str], str] = {}
        establish_positions: dict[tuple[str, str], int] = {}
        establish_event_id: dict[tuple[str, str], str] = {}

        for attr in all_attrs:
            for e in cast:
                state[(e, attr)] = rng.choice(ATTR_VALUES[attr])

        event_idx = 0
        for arc_i in range(arcs_per_doc):
            scene_id = arc_i
            e = rng.choice(cast)
            attr = rng.choice(all_attrs)
            value = rng.choice(ATTR_VALUES[attr])
            case_id = f"case-{global_doc_id:05d}-{arc_i:02d}-{(global_doc_id * 97 + arc_i * 13) % 100000:05d}"

            est_sent, est_template, est_verb = _render_establish(e, attr, value, rng.choice(settings), rng)
            est_start, _, _ = _append_sentence(parts, est_sent)
            est_value_pos = est_sent.lower().find(value.lower())
            est_token_index = est_start + max(0, est_value_pos)

            key = (e, attr)
            state[key] = value
            establish_positions[key] = est_token_index
            establish_event_id[key] = f"doc{doc_id}_event{event_idx}"

            events_meta.append({
                "event_id": f"doc{doc_id}_event{event_idx}",
                "event_type": "establish",
                "scene_id": scene_id,
                "template_id": est_template,
                "verb": est_verb,
                "entity": e,
                "attribute": attr,
                "value": value,
                "token_index": est_token_index,
            })
            scene_events.append((est_start, scene_id))
            tuples.append({"block": max(0, est_token_index // block_size), "tuple": [e, attr, value], "event": "establish"})
            if e in last_mention_by_entity:
                coref_row = {"entity": e, "antecedent_block": last_mention_by_entity[e], "mention_block": max(0, est_token_index // block_size)}
            else:
                coref_row = None
            last_mention_by_entity[e] = max(0, est_token_index // block_size)
            event_idx += 1

            ref_sent = f"Registry clerks linked this commitment to {case_id} for later cross-checking in the docket."
            ref_start, _, _ = _append_sentence(parts, ref_sent)
            scene_events.append((ref_start, scene_id))
            events_meta.append(
                {
                    "event_id": f"doc{doc_id}_event{event_idx}",
                    "event_type": "reference_tag",
                    "scene_id": scene_id,
                    "template_id": "reference_tag_1",
                    "verb": "linked",
                    "entity": e,
                    "attribute": attr,
                    "value": case_id,
                    "token_index": ref_start,
                }
            )
            event_idx += 1

            annex_tags = _build_annex_tags(global_doc_id, arc_i, n=4)
            annex_sent = (
                f"In the annex index, clerks filed corroboration markers "
                f"{annex_tags[0]}, {annex_tags[1]}, {annex_tags[2]}, and {annex_tags[3]} for audit traceability."
            )
            annex_start, _, _ = _append_sentence(parts, annex_sent)
            scene_events.append((annex_start, scene_id))
            events_meta.append(
                {
                    "event_id": f"doc{doc_id}_event{event_idx}",
                    "event_type": "annex_markers",
                    "scene_id": scene_id,
                    "template_id": "annex_markers_1",
                    "verb": "filed",
                    "entity": e,
                    "attribute": attr,
                    "value": "|".join(annex_tags),
                    "token_index": annex_start,
                }
            )
            event_idx += 1

            forbidden = {value.lower()}
            distractor_n = rng.randint(min_distractor_events, max_distractor_events)
            for _ in range(distractor_n):
                d_sent, d_template, d_verb = _render_distractor(cast, settings, forbidden, rng)
                d_start, _, _ = _append_sentence(parts, d_sent)
                scene_events.append((d_start, scene_id))
                d_entity = rng.choice(cast)
                events_meta.append({
                    "event_id": f"doc{doc_id}_event{event_idx}",
                    "event_type": "distractor",
                    "scene_id": scene_id,
                    "template_id": d_template,
                    "verb": d_verb,
                    "entity": d_entity,
                    "attribute": "",
                    "value": "",
                    "token_index": d_start,
                })
                event_idx += 1

            if arc_i < updates_per_doc:
                ue = rng.choice(cast)
                uattr = rng.choice(all_attrs)
                old = state[(ue, uattr)]
                cands = [v for v in ATTR_VALUES[uattr] if v != old]
                uvalue = rng.choice(cands) if cands else old
                u_sent, u_template, u_verb = _render_update(ue, uattr, uvalue, rng.choice(settings), rng)
                u_start, _, _ = _append_sentence(parts, u_sent)
                u_pos = u_sent.lower().find(uvalue.lower())
                u_token_index = u_start + max(0, u_pos)
                state[(ue, uattr)] = uvalue
                establish_positions[(ue, uattr)] = u_token_index
                establish_event_id[(ue, uattr)] = f"doc{doc_id}_event{event_idx}"
                scene_events.append((u_start, scene_id))
                events_meta.append({
                    "event_id": f"doc{doc_id}_event{event_idx}",
                    "event_type": "update",
                    "scene_id": scene_id,
                    "template_id": u_template,
                    "verb": u_verb,
                    "entity": ue,
                    "attribute": uattr,
                    "value": uvalue,
                    "token_index": u_token_index,
                })
                tuples.append({"block": max(0, u_token_index // block_size), "tuple": [ue, uattr, uvalue], "event": "update"})
                event_idx += 1

            use_value = state[key]
            include_refresh = bool(rng.random() < refresh_within_k_rate)
            bridge_sent, bridge_template, bridge_verb = _render_bridge(e, attr, use_value, rng.choice(settings), include_refresh, rng)
            bridge_start, _, _ = _append_sentence(parts, bridge_sent)
            scene_events.append((bridge_start, scene_id))
            events_meta.append({
                "event_id": f"doc{doc_id}_event{event_idx}",
                "event_type": "bridge_refresh" if include_refresh else "bridge_neutral",
                "scene_id": scene_id,
                "template_id": bridge_template,
                "verb": bridge_verb,
                "entity": e,
                "attribute": attr,
                "value": use_value if include_refresh else "",
                "token_index": bridge_start,
            })
            event_idx += 1

            use_sent, use_template, use_verb = _render_use(e, attr, use_value, rng.choice(settings), rng)
            use_start, use_end, _ = _append_sentence(parts, use_sent)
            use_value_pos = use_sent.lower().find(use_value.lower())
            use_token_index = use_start + max(0, use_value_pos)
            scene_events.append((use_start, scene_id))
            events_meta.append({
                "event_id": f"doc{doc_id}_event{event_idx}",
                "event_type": "use",
                "scene_id": scene_id,
                "template_id": use_template,
                "verb": use_verb,
                "entity": e,
                "attribute": attr,
                "value": use_value,
                "token_index": use_token_index,
            })
            tuples.append({"block": max(0, use_token_index // block_size), "tuple": [e, attr, use_value], "event": "use"})
            if coref_row:
                # Added later into record if present.
                pass
            if e in last_mention_by_entity:
                mention_block = max(0, use_token_index // block_size)
                coref_entry = {
                    "entity": e,
                    "antecedent_block": last_mention_by_entity[e],
                    "mention_block": mention_block,
                }
            else:
                coref_entry = None
            last_mention_by_entity[e] = max(0, use_token_index // block_size)

            dependency_edges.append({
                "edge_id": f"doc{doc_id}_edge{len(dependency_edges)}",
                "entity": e,
                "attribute": attr,
                "value": use_value,
                "establish_token_index": int(establish_positions[key]),
                "use_token_index": int(use_token_index),
                "distance_tokens": int(use_token_index - establish_positions[key]),
                "governing_event_id": establish_event_id[key],
                "use_event_id": f"doc{doc_id}_event{event_idx}",
                "local_window_k": int(local_window_k),
                "lexical_refresh_within_k": False,
                "is_long_range": False,
            })
            event_idx += 1

            if rng.random() < contradiction_rate:
                wrong = rng.choice([v for v in ATTR_VALUES[attr] if v != use_value])
                c_sent, c_template, c_verb = _render_contradiction(e, attr, use_value, wrong, rng.choice(settings), rng)
                c_start, _, _ = _append_sentence(parts, c_sent)
                c_span = [c_start, c_start + len(c_sent)]
                contradictions.append({
                    "block": max(0, c_start // block_size),
                    "span": c_span,
                    "label": "state_conflict",
                    "tuple": [e, attr, wrong],
                })
                scene_events.append((c_start, scene_id))
                events_meta.append({
                    "event_id": f"doc{doc_id}_event{event_idx}",
                    "event_type": "contradiction",
                    "scene_id": scene_id,
                    "template_id": c_template,
                    "verb": c_verb,
                    "entity": e,
                    "attribute": attr,
                    "value": wrong,
                    "token_index": c_start,
                })
                event_idx += 1

        text = " ".join(parts)
        input_ids = tokenizer.encode(text)
        blocks = _blocks_from_tokens(input_ids, block_size)

        scene_events = sorted(scene_events)
        gold_z: list[int] = []
        idx = 0
        cur_scene = 0
        for b in blocks:
            start = int(b["start"])
            while idx < len(scene_events) and scene_events[idx][0] <= start:
                cur_scene = int(scene_events[idx][1])
                idx += 1
            gold_z.append(cur_scene)

        coref: list[dict] = []
        last_block_for_entity: dict[str, int] = {}
        for ev in events_meta:
            ent = str(ev.get("entity", ""))
            if not ent:
                continue
            b = max(0, int(ev.get("token_index", 0)) // block_size)
            if ent in last_block_for_entity:
                coref.append({"entity": ent, "antecedent_block": last_block_for_entity[ent], "mention_block": b})
            last_block_for_entity[ent] = b

        for edge in dependency_edges:
            use_idx = int(edge["use_token_index"])
            val = str(edge["value"])
            refreshed = _lexical_refresh_within_window(text, val, use_idx, local_window_k, tokenizer)
            edge["lexical_refresh_within_k"] = bool(refreshed)
            edge["is_long_range"] = bool(int(edge["distance_tokens"]) > local_window_k and not refreshed)

        out.append(
            {
                "text": text,
                "input_ids": input_ids,
                "blocks": blocks,
                "gold_z": gold_z,
                "gold_entities": tuples,
                "gold_coref": coref,
                "gold_contradictions": contradictions,
                "meta": {
                    "doc_id": doc_id,
                    "global_doc_id": global_doc_id,
                    "source": "naturalistic_controlled_longrange_v1",
                    "seed": seed,
                    "block_size": block_size,
                    "local_window_k": local_window_k,
                    "refresh_within_k_rate": refresh_within_k_rate,
                    "settings": settings,
                    "surface_events": events_meta,
                    "dependency_edges": dependency_edges,
                },
            }
        )

    return out


def summarize_surface(records: list[dict]) -> dict:
    verbs: Counter[str] = Counter()
    templates: Counter[str] = Counter()
    words: Counter[str] = Counter()
    dep_distances: list[int] = []
    doc_ttrs: list[float] = []
    edge_count = 0
    refreshed_edges = 0
    long_nonrefresh_edges = 0

    for rec in records:
        for ev in rec.get("meta", {}).get("surface_events", []):
            v = str(ev.get("verb", "")).strip().lower()
            t = str(ev.get("template_id", "")).strip().lower()
            if v:
                verbs[v] += 1
            if t:
                templates[t] += 1
        doc_words = _tokenize_words(str(rec.get("text", "")))
        if doc_words:
            doc_ttrs.append(float(len(set(doc_words)) / len(doc_words)))
        for w in doc_words:
            words[w] += 1
        for edge in rec.get("meta", {}).get("dependency_edges", []):
            edge_count += 1
            dep_distances.append(int(edge.get("distance_tokens", 0)))
            if bool(edge.get("lexical_refresh_within_k", False)):
                refreshed_edges += 1
            if bool(edge.get("is_long_range", False)):
                long_nonrefresh_edges += 1

    total_words = sum(words.values())
    ttr = float(len(words) / max(1, total_words))
    mean_doc_ttr = float(sum(doc_ttrs) / max(1, len(doc_ttrs)))
    total_verbs = sum(verbs.values())
    total_templates = sum(templates.values())
    top_verb = verbs.most_common(1)[0] if verbs else ("", 0)
    top_template = templates.most_common(1)[0] if templates else ("", 0)

    return {
        "verb_counts": dict(verbs.most_common()),
        "template_counts": dict(templates.most_common()),
        "top_verb": {"item": top_verb[0], "count": int(top_verb[1]), "share": float(top_verb[1] / max(1, total_verbs))},
        "top_template": {
            "item": top_template[0],
            "count": int(top_template[1]),
            "share": float(top_template[1] / max(1, total_templates)),
        },
        "template_entropy": _entropy(templates),
        "type_token_ratio": ttr,
        "mean_document_type_token_ratio": mean_doc_ttr,
        "dependency_distance_tokens": dep_distances,
        "edge_count": int(edge_count),
        "lexical_refresh_within_k_fraction": float(refreshed_edges / max(1, edge_count)),
        "nonlocal_nonrefreshed_fraction": float(long_nonrefresh_edges / max(1, edge_count)),
    }


def pool_summary() -> dict:
    return {
        "entity_name_pool": len(NAMES),
        "attribute_types": len(ATTR_VALUES),
        "values_per_attribute": {k: len(v) for k, v in ATTR_VALUES.items()},
        "settings_pool": len(SETTINGS),
        "connector_pool": len(CONNECTORS),
        "distractor_verb_pool": len(DISTRACTOR_VERBS),
        "distractor_template_pool": 12,
    }



def build_harder_records(num_docs: int, seed: int, refresh_rate: float, local_window: int = 512, arcs_per_doc: int = 6) -> list[dict]:
    rows = generate_naturalistic_controlled_source({
        "num_docs": num_docs,
        "seed": seed,
        "block_size": 64,
        "local_window_k": local_window,
        "arcs_per_doc": arcs_per_doc,
        "updates_per_doc": 2,
        "min_distractor_events": 8,
        "max_distractor_events": 18,
        "num_entities": 12,
        "contradiction_rate": 0.12,
        "refresh_within_k_rate": refresh_rate,
    })
    for row in rows:
        row["tokens"] = list(row["input_ids"])
        row["block_states"] = list(row.get("gold_z", []))
        row["vocab_size"] = 256
        row["source"] = row.get("meta", {}).get("source", "naturalistic_controlled_longrange_v1")
        row["dependency_edges"] = list(row.get("meta", {}).get("dependency_edges", []))
    return rows


def surface_summary(rows: list[dict]) -> dict:
    raw = summarize_surface(rows)
    distances = raw.get("dependency_distance_tokens", [])
    return {
        "edge_count": raw.get("edge_count", 0),
        "realized_refresh_fraction": raw.get("lexical_refresh_within_k_fraction", 0.0),
        "nonlocal_nonrefreshed_fraction": raw.get("nonlocal_nonrefreshed_fraction", 0.0),
        "mean_dependency_distance_tokens": sum(distances) / max(1, len(distances)),
    }


def write_harder_corpus(out_dir: Path, num_docs: int, seed: int, refresh_rate: float, local_window: int) -> dict:
    from .io import split_rows, write_json, write_jsonl
    rows = build_harder_records(num_docs, seed, refresh_rate, local_window=local_window)
    splits = split_rows(rows)
    for name, part in splits.items():
        write_jsonl(part, out_dir / f"{name}.jsonl")
    manifest = {
        "source": "naturalistic_controlled_longrange_v1",
        "seed": seed,
        "num_docs": num_docs,
        "refresh_rate": refresh_rate,
        "local_window": local_window,
        "surface_summary": surface_summary(rows),
        "files": {k: f"{k}.jsonl" for k in splits},
    }
    write_json(manifest, out_dir / "manifest.json")
    return manifest

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw/naturalistic_source.jsonl.zst")
    parser.add_argument("--num-docs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--local-window-k", type=int, default=512)
    parser.add_argument("--refresh-within-k-rate", type=float, default=0.0)
    args = parser.parse_args()

    cfg = {
        "num_docs": args.num_docs,
        "seed": args.seed,
        "block_size": args.block_size,
        "local_window_k": args.local_window_k,
        "refresh_within_k_rate": args.refresh_within_k_rate,
    }
    records = generate_naturalistic_controlled_source(cfg)
    out = write_jsonl_zst(records, Path(args.out))
    summary = summarize_surface(records)
    print(
        {
            "wrote_records": len(records),
            "out": str(out),
            "edge_count": summary["edge_count"],
            "lexical_refresh_within_k_fraction": summary["lexical_refresh_within_k_fraction"],
            "nonlocal_nonrefreshed_fraction": summary["nonlocal_nonrefreshed_fraction"],
            "top_verb_share": summary["top_verb"]["share"],
            "top_template_share": summary["top_template"]["share"],
        }
    )


if __name__ == "__main__":
    main()