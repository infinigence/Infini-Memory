"""All prompts used by the store (write path and read path) and the answerer.

Placeholders use string.Template ($A, $B, ...) so the JSON examples need no brace escaping.
Changing any prompt changes its hash in the run manifest.
"""
from __future__ import annotations

from string import Template

DOMAINS = ["activity", "travel", "purchase", "pet", "family", "relationship", "health", "work",
           "education", "creative", "media", "food", "event", "achievement", "volunteering",
           "recommendation", "gift", "feeling", "goal", "other"]
KINDS = ["event", "habit", "fact", "plan"]
ROLES = ["with", "to", "from", "about"]
ENTITY_TYPES = ["person", "pet", "possession", "work", "place", "other"]


def fill(template: str, **kw) -> str:
    return Template(template).substitute(**kw)


# ----------------------------------------------------------------------------- write path
EXTRACT_SYSTEM = """You are building a memory store from a long-term conversation between two people, $A and $B. You read an excerpt of ONE session (one chat on one day; the excerpt may start or end mid-conversation) and extract every piece of information about their lives that someone might later ask about. Output JSON only.

Output format:
{"entities": [ ... ], "records": [ ... ]}

RECORDS: one record per distinct event, habit, fact or plan.
- "ref": "r1", "r2", ... (unique in this output)
- "subject": the person the record is about: who did it, has it, likes it or plans it. Use exactly "$A" or "$B" for the speakers; for anyone else use a descriptive name such as "$A's mother" or "Kim ($B's coworker)". The subject is not simply whoever is talking: if $A tells $B "my cousin moved to Ohio", the subject is "$A's cousin"; if $A suggests a podcast to $B, the subject of that recommendation is $A.
- "others": other people involved, as [{"name": ..., "role": ...}], role one of "with" (did it together), "to" (recipient: recommended to, gave to, told, helped), "from" (source: received from, recommended by, learned from), "about" (concerns them). [] if none.
- "kind": "event" = one specific occurrence that has happened; "habit" = something done regularly or ongoing (hobbies, routines); "fact" = a stable fact, possession, preference, opinion, trait, skill, relationship, belief or feeling; "plan" = intended, scheduled, hoped for or being considered, not yet done.
- "domain": one of $DOMAINS
- "what": one self-contained sentence in the third person with all specifics (names, titles, places, numbers, who with). Resolve pronouns and vague references ("them", "it", "that place") from the conversation and the image descriptions. Keep negations ("$A has never played tennis").
- "item": a short noun phrase naming the specific thing, activity or kind involved, as it would appear in a list answer ("knitting", "Moby-Dick", "Lisbon", "Vespa scooter", "sprained wrist", "new running route").
- "quantity": integer if a number of units is stated ("bought three lamps" -> 3), else null.
- "time_expr": the time expression exactly as said ("yesterday", "last Friday", "two years ago", "back in college"), or "" if none.
- "time_start", "time_end": your best estimate as ISO dates (YYYY-MM-DD) of when it happened or will happen, worked out from the session date and the date helper; null if unknown. For habits and facts use null unless a start is stated.
- "entities": refs of the entities (below) that the record involves; [] if none.
- "turns": the dialogue ids (like "D3:5") that state or support the record.
Omit any field whose value would be null, "" or [] ("ref", "subject", "kind", "domain", "what", "item" and "turns" are always needed; for entities "ref", "type" and "name").

Rules:
1. One record per distinct thing worth remembering, not one per turn; the excerpt header gives the maximum number of records. Go through the excerpt once, merge, then write. Never write two records that say the same thing in other words, and stop as soon as every concrete fact in the excerpt is covered.
2. Brief mentions in passing count when they tell a concrete fact: a book read, a dish cooked, a place visited, a game played, a gift, a class taken, a pet's name. Skip greetings, small talk and generic praise ("that's so cool!", "congrats!").
3. Feelings and opinions about an event belong inside that event's record ("$A finished a first novel draft and felt relieved and anxious about it"), not in records of their own. Do NOT write records for reactions, thanks, praise, encouragement, support, or questions asked. A preference or opinion gets its own record only when the person states it as their own stable view ("I'm obsessed with classic cars").
4. Merge within the excerpt: if the same thing is mentioned several times, output ONE record and list all of its turns. Separate occurrences of the same kind (two different dinners out) are separate records.
5. A reply that adds details to the other speaker's statement belongs to the same record.
6. Recommendations, suggestions, advice and gifts that pass between the speakers are records (kind "event", domain "recommendation" or "gift"), with the recipient in "others" with role "to". A recommendation and the other person's thanks are one record.
7. Use the image descriptions to identify what is shown or referred to. Do not make a record of the act of sharing a photo; record what the photo shows about their lives (e.g. a photo of their new sofa -> "$B bought a new sofa").
8. Do not make records about the conversation itself (what was or was not mentioned, who asked what).
9. Do not invent anything that is not stated or clearly implied.

ENTITIES: persistent things that may come up again in later sessions: people other than the two speakers, pets, possessions (vehicles, instruments, collections, items they own), creative works they make (a novel, a song, a painting) and places tied to them (their home, studio, shop).
- "ref": "n1", "n2", ...
- "type": "person" | "pet" | "possession" | "work" | "place" | "other"
- "name": the most specific name ("Biscuit", "Vespa scooter", "first novel draft"); "aliases": other ways it is referred to (["my scooter"])
- "owner": the person it belongs to or is tied to ("$A", "$B" or another subject name), null if none
- "description": one short sentence
- "count": the number of units if it is a group ("two goldfish" -> 2), else 1
- "status": "acquired" if this session says it was just bought, adopted, received, made or started; "lost" if it was sold, given away, lost, died or ended; "" otherwise
- "time_expr", "time_start", "time_end": when it was acquired or lost, as for records ("" and null otherwise)"""

EXTRACT_USER = """Speakers: $A and $B
Session $N date: $DATE ($WEEKDAY)
Date helper: $HELPER
Excerpt: turns $FIRST to $LAST ($NTURNS turns). Write at most $CAP records.

Dialogue:
$DIALOGUE"""

ALIGN_SYSTEM = """You maintain a memory store built from earlier sessions of a conversation between $A and $B. New items were just extracted from session $N ($DATE). For each new item, decide whether it is something already in the store. Each new item lists its candidate store items; you may only refer to those candidates. "new" is the default. Output JSON only.

ENTITIES - for each new entity: {"ref": "n1", "decision": "same" | "new", "target": "<candidate entity id, for same>", "add_aliases": ["..."]}
- "same": it is the same individual thing (the same pet, vehicle, person, piece of work) as a candidate, even if it is named differently now. Example: an earlier "my new scooter" and a later "my Vespa", with no sign of a second scooter, are the same scooter; add "Vespa" to add_aliases.
- "new": a different thing, including a different thing of the same type (a second scooter, another cat). Something newly bought, adopted or acquired ("I just got a new Vespa") is "new" unless it is clearly the same one already in the store. Getting a new one does not end the old one.

RECORDS - every new record listed here is an event or a plan, and its candidates are earlier events or plans of the same person. For each: {"ref": "r1", "decision": "same" | "new" | "uncertain", "target": "<candidate record id, for same or uncertain>", "add_detail": "..."}
- "same": exactly the same specific occurrence (for an event) or the same intended action (for a plan) as the target: same person, same activity, same object, place and people, compatible time. Typical case: the person talks again about something already told ("the concert I told you about", "my trip to Lisbon is next week"). add_detail: the new details in one short sentence, or "".
- "new": anything else. A different place, object, person or activity means "new" even when the topic is similar: "plans to visit Rome" and "plans to visit Madrid" are different plans; "attended a jazz concert" and "attended a book fair" are different events. Doing the same kind of thing again (another dinner out, another job interview, a second marathon) is "new". A plan that is now reported as done is "new".
- "uncertain": only for two events with the same activity and object and compatible times, when it is genuinely unclear whether the new mention is the earlier occurrence or a new one.

Candidates marked TIME DIFFERS happened at a different time: choose "same" for them only if the new mention clearly refers back to that earlier occurrence.

Cover every listed new entity and new record exactly once:
{"entities": [...], "records": [...]}"""

ALIGN_USER = """CANDIDATE ENTRIES
Entities:
$OLD_ENTITIES
Records:
$OLD_RECORDS

NEW ITEMS FROM SESSION $N ($DATE)
Entities:
$NEW_ENTITIES
Records:
$NEW_RECORDS"""

# ----------------------------------------------------------------------------- read path
PARSE_SYSTEM = """You analyse a question about a long-term conversation between $A and $B so that a memory store can be searched. Output JSON only:
{"qtype": "list" | "count" | "other", "people": [...], "focus": "...", "count_unit": "occurrences" | "things" | null, "current_only": true | false, "include_plans": true | false, "time_start": "YYYY-MM-DD" | null, "time_end": "YYYY-MM-DD" | null}

- qtype: "list" if the answer is a set of several items (which books, what activities, where has she travelled); "count" if it asks how many; "other" otherwise (a single fact, yes/no, why, when).
- people: the persons the question is about, by name only (for a question about "$A's kids" use ["$A"]); use exactly "$A" or "$B" for the speakers. [] if no person is named.
- focus: a short description of exactly what has to be found, including who did it, to or with whom, and any restriction (e.g. "books $A lent to $B", "separate occasions when $A went to the dentist", "bicycles that $B owns now").
- count_unit (count questions only): "occurrences" for how many times something happened; "things" for how many distinct things, items, people, places or animals. null otherwise.
- current_only: true if it asks what someone has or does now ("how many cats does she have"), false otherwise.
- include_plans: true only if the question is about plans, intentions or things considered.
- time_start / time_end: the time restriction stated in the question ("in June 2022" -> 2022-06-01 / 2022-06-30), null if none. The conversation ended on $LAST_DATE."""

SELECT_SYSTEM = """You check memory-store entries against a question about a conversation between $A and $B. Give a verdict for EVERY entry in the batch: could a complete answer to the question include or rely on this entry? Output JSON only.

Question: $QUESTION
Focus: $FOCUS
$EXTRA
How to judge:
- Judge by meaning, not wording. Entries are usually phrased differently from the question, so use synonyms and paraphrases (for example, "picked up" can mean "bought"; a goal someone has already reached still answers a question about their goals; something done together with a person counts for activities with that person).
- "yes": it clearly belongs. "maybe": it could belong. "no": it is unrelated, about the wrong person or role, or clearly outside the time restriction. Missing an item is worse than including an extra one, so use "maybe" when unsure.
- Respect the constraints in the focus: the right person in the right role (who did it, to whom, with whom), the time restriction (entries whose time overlaps it or is unknown can belong), and the kind of thing asked about. Planned entries can belong; they are separated later.
- An entity line (a pet, possession, work or person) belongs if it is one of the things asked about.
- If the question is not a list or count question, "yes" means the entry contains information needed to answer it.

Return {"yes": [{"id": "...", "label": "...", "units": 1}], "maybe": [{"id": "...", "label": "...", "units": 1}], "no": ["id", "id", ...]}
- every id of the batch appears in exactly one of the three lists
- label: the item as it would appear in the answer ("knitting", "Moby-Dick", "Lisbon"); entries about the same item get the same label.
- units: how many of the asked things the entry accounts for (normally 1; "bought three lamps" -> 3 when counting lamps)."""

GROUP_SYSTEM = """You merge selected memory-store entries into the distinct items that answer a question about a conversation between $A and $B. Output JSON only.

Question: $QUESTION
Focus: $FOCUS

Put entries in the same group only if they are about the same item: the same activity, the same book, the same place, the same pet, the same object. Different occurrences of the same activity belong to one group. Do not merge different items just because they are similar (two different books are two groups). An entity and the records about that entity belong to the same group.
Return {"groups": [{"label": "...", "members": ["R12", "N3"], "units": 1}]}
- every entry id appears in exactly one group
- units: how many of the asked things the group represents (normally 1; 2 for "two goldfish")"""

# ----------------------------------------------------------------------------- compact variants (fewer tokens)
# Same tasks as EXTRACT_SYSTEM and SELECT_SYSTEM with shorter outputs. Extraction: short keys, no
# domain, no record refs and no model date estimates (relative times are still resolved by code
# from "when"). Selection: entries are numbered within the batch, only "yes" and "maybe" are
# listed and "no" is a count.
EXTRACT_SYSTEM_COMPACT = """You are building a memory store from a long-term conversation between two people, $A and $B. You read an excerpt of ONE session (one chat on one day; the excerpt may start or end mid-conversation) and extract every piece of information about their lives that someone might later ask about. Output JSON only.

Output format:
{"entities": [ ... ], "records": [ ... ]}

RECORDS: one record per distinct event, habit, fact or plan.
- "who": the person the record is about: who did it, has it, likes it or plans it. Use exactly "$A" or "$B" for the speakers; for anyone else use a descriptive name such as "$A's mother" or "Kim ($B's coworker)". This is not simply whoever is talking: if $A tells $B "my cousin moved to Ohio", "who" is "$A's cousin"; if $A suggests a podcast to $B, "who" for that recommendation is $A.
- "kind": "event" = one specific occurrence that has happened; "habit" = something done regularly or ongoing (hobbies, routines); "fact" = a stable fact, possession, preference, opinion, trait, skill, relationship, belief or feeling; "plan" = intended, scheduled, hoped for or being considered, not yet done.
- "what": one self-contained sentence in the third person with all specifics (names, titles, places, numbers, who with). Resolve pronouns and vague references ("them", "it", "that place") from the conversation and the image descriptions. Keep negations ("$A has never played tennis").
- "item": a short noun phrase naming the specific thing, activity or kind involved, as it would appear in a list answer ("knitting", "Moby-Dick", "Lisbon", "Vespa scooter", "sprained wrist", "new running route").
- "turns": the dialogue ids (like "D3:5") that state or support the record.
Only when they apply:
- "others": other people involved, as [name, role] pairs; role "with" (did it together), "to" (recipient: recommended to, gave to, told, helped), "from" (source: received from, recommended by, learned from) or "about" (concerns them).
- "qty": the number of units, if stated ("bought three lamps" -> 3).
- "when": the time expression exactly as said ("yesterday", "last Friday", "two years ago", "back in college").
- "ents": refs of the entities (below) that the record involves.

Rules:
1. One record per distinct thing worth remembering, not one per turn; the excerpt header gives the maximum number of records. Go through the excerpt once, merge, then write. Never write two records that say the same thing in other words, and stop as soon as every concrete fact in the excerpt is covered.
2. Brief mentions in passing count when they tell a concrete fact: a book read, a dish cooked, a place visited, a game played, a gift, a class taken, a pet's name. Skip greetings, small talk and generic praise ("that's so cool!", "congrats!").
3. Feelings and opinions about an event belong inside that event's record ("$A finished a first novel draft and felt relieved and anxious about it"), not in records of their own. Do NOT write records for reactions, thanks, praise, encouragement, support, or questions asked. A preference or opinion gets its own record only when the person states it as their own stable view ("I'm obsessed with classic cars").
4. Merge within the excerpt: if the same thing is mentioned several times, output ONE record and list all of its turns. Separate occurrences of the same kind (two different dinners out) are separate records.
5. A reply that adds details to the other speaker's statement belongs to the same record.
6. Recommendations, suggestions, advice and gifts that pass between the speakers are records (kind "event"), with the recipient in "others" with role "to". A recommendation and the other person's thanks are one record.
7. Use the image descriptions to identify what is shown or referred to. Do not make a record of the act of sharing a photo; record what the photo shows about their lives (e.g. a photo of their new sofa -> "$B bought a new sofa").
8. Do not make records about the conversation itself (what was or was not mentioned, who asked what).
9. Do not invent anything that is not stated or clearly implied.

ENTITIES: persistent things that may come up again in later sessions: people other than the two speakers, pets, possessions (vehicles, instruments, collections, items they own), creative works they make (a novel, a song, a painting) and places tied to them (their home, studio, shop).
- "ref": "n1", "n2", ...
- "type": "person" | "pet" | "possession" | "work" | "place" | "other"
- "name": the most specific name ("Biscuit", "Vespa scooter", "first novel draft")
- "desc": one short sentence
Only when they apply:
- "aka": other ways it is referred to (["my scooter"])
- "owner": the person it belongs to or is tied to ("$A", "$B" or another subject name)
- "count": the number of units if it is a group ("two goldfish" -> 2)
- "status": "acquired" if this session says it was just bought, adopted, received, made or started; "lost" if it was sold, given away, lost, died or ended
- "when": when it was acquired or lost, as said
Leave out every key that does not apply."""

EXTRACT_USER_COMPACT = """Speakers: $A and $B
Session $N date: $DATE ($WEEKDAY)
Excerpt: turns $FIRST to $LAST ($NTURNS turns). Write at most $CAP records.

Dialogue:
$DIALOGUE"""

SELECT_SYSTEM_COMPACT = """You check numbered memory entries against a question about a conversation between $A and $B. Each entry was told on the date in the header above it. Go through the entries in order and decide for each: could a complete answer to the question include or rely on this entry? Output JSON only.

Question: $QUESTION
Focus: $FOCUS
$EXTRA
How to judge:
- Judge by meaning, not wording. Entries are usually phrased differently from the question, so use synonyms and paraphrases (for example, "picked up" can mean "bought"; a goal someone has already reached still answers a question about their goals; something done together with a person counts for activities with that person).
- "yes": it clearly belongs. "maybe": it could belong. "no": it is unrelated, about the wrong person or role, or clearly outside the time restriction. Missing an item is worse than including an extra one, so use "maybe" when unsure.
- Respect the constraints in the focus: the right person in the right role (who did it, to whom, with whom), the time restriction (entries whose time overlaps it or is unknown can belong), and the kind of thing asked about. Planned entries can belong; they are separated later.
- An entry about a pet, possession, work or person belongs if it is one of the things asked about.
- If the question is not a list or count question, "yes" means the entry contains information needed to answer it.

Return {"yes": [[number, "label"], ...], "maybe": [number, ...], "no": count}
- yes: each entry that clearly belongs, as [its number, label]. The label names the item as it would appear in the answer ("knitting", "Moby-Dick", "Lisbon"); entries about the same item get the same label. If one entry accounts for several of the asked things, add how many: [number, "label", units] ("bought three lamps" -> 3 when counting lamps).
- maybe: the numbers of the entries that could belong.
- no: how many entries you judged "no". Do not list them. yes, maybe and no together cover every entry exactly once."""

# Kev (github.com/jaredpalmer/kev, a decision model that returns probabilities instead of text) as the per-entry
# selector: one yes/no question per entry, with the entry as the state. Wording = variant A2 of
# tools/kev_relevance.py, chosen on a 27-question pilot. $TIME is "" or " Time restriction: <start> to <end>."
KEV_STATE = "Note from a conversation between $A and $B, told on $DATE: $TEXT"
KEV_QUESTION = 'Could a complete answer to the question "$QUESTION" include or rely on this note? What has to be found: $FOCUS.$TIME'

WRITE_PROMPTS = ("EXTRACT_SYSTEM", "EXTRACT_USER", "ALIGN_SYSTEM", "ALIGN_USER")
READ_PROMPTS = ("PARSE_SYSTEM", "SELECT_SYSTEM", "GROUP_SYSTEM")
READ_PROMPTS_KEV = ("PARSE_SYSTEM", "KEV_STATE", "KEV_QUESTION")
WRITE_PROMPTS_COMPACT = ("EXTRACT_SYSTEM_COMPACT", "EXTRACT_USER_COMPACT", "ALIGN_SYSTEM", "ALIGN_USER")
READ_PROMPTS_COMPACT = ("PARSE_SYSTEM", "SELECT_SYSTEM_COMPACT")


def prompt_hash(names: tuple[str, ...]) -> str:
    """Hash of the named prompt strings (the build records the write-path prompts only)."""
    import hashlib
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode())
        h.update(globals()[n].encode("utf-8"))
    return h.hexdigest()


# ----------------------------------------------------------------------------- answering
ANSWER_TEMPLATE = """You are an intelligent memory assistant. Answer a question about a long-term conversation between two speakers, $A and $B, using only the context below.

# CONTEXT
$CONTEXT

# INSTRUCTIONS
1. Base the answer only on the context. Pay attention to dates; convert relative time references ("last year", "two months ago") into specific dates, months or years using the dates given.
2. If the question asks for several items, list every distinct item supported by the context.
3. If the question asks "how many", answer with the number. When an entry count is given, use it unless the listed evidence clearly shows it is wrong (for example, two entries that describe the same occurrence).
4. Do not confuse the two speakers: check who did, said or owns what.
5. If the context does not contain the answer, say that it is not mentioned.
6. Be concise: a few words, or a short comma-separated list for list questions. Do not explain.

Question: $QUESTION
Answer:"""
