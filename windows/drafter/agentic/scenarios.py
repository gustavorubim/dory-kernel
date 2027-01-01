"""Deterministic, in-memory tool worlds. No generated string is ever executed."""
import dataclasses
import json
import random
import re
import subprocess
import sys
from lab import HERE, ROOT

AGENT = ROOT / "worktrees/win-agentic-bench/windows/agentic"
for file in ["chat.py", "fetch.py"]:
    assert (AGENT / file).read_bytes().replace(b"\r\n", b"\n") == subprocess.check_output(
        ["git", "show", f"ab745d2:windows/agentic/{file}"], cwd=ROOT).replace(b"\r\n", b"\n")
sys.path.insert(0, str(AGENT))
import chat  # Pinned Dory renderer and local tokenizer. No BFCL data or external calls.

CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
STOP = [2, 11]
CTX = 4096
# Each line specifies a family, the two available functions, the entity, the
# two keys, the operation, the measured quantity and an extra field.
FAMILIES = {
    "train": """
equipment|find_devices|reserve_gear|portable recorder|model|device_ref|reserve|days_available|shelf
build|list_pipelines|read_failure_log|test pipeline|project|job_id|read the log for|failed_tests|branch
garden|search_beds|measure_moisture|seed bed|plot|bed_key|check moisture for|water_percent|variety
books|lookup_titles|borrow_volume|reference book|title|copy_number|borrow|page_count|edition
alerts|query_sensors|acknowledge_alert|sensor alert|room|alert_uid|acknowledge|minutes_open|probe
music|lookup_concert|hold_seat|recital|series|concert|hold a seat for|places_left|hall
ceramics|list_kilns|read_firing_state|kiln|studio|unit|inspect|degrees|chamber
queue|locate_delivery|trace_parcel|shipment|sender|parcel_code|trace|days_in_transit|checkpoint
quality|catalog_runs|show_diff|regression run|suite|run_uuid|inspect differences for|changed_lines|component
weather|stations_near|forecast_detail|weather station|place|station_id|fetch a forecast for|wind_kph|direction
supplies|catalog_scan|request_restock|consumable|material|sku|reorder|units_left|warehouse
art|locate_canvas|tag_artwork|watercolor|artist|accession|mark for display|age_years|medium
transit|find_shuttles|check_delay|shuttle|campus|route_no|check service for|delay_minutes|terminal
editing|list_manuscripts|inspect_revision|draft article|writer|revision|review|word_count|topic
code|find_modules|module_size|library module|package|file_key|measure|size_bytes|language
sports|find_meets|enter_race|tournament|district|meet_id|enter|entries|venue
dam|show_reservoirs|inspect_meter|reservoir|valley|gauge|check the meter for|depth_m|outflow
tasks|scan_cards|claim_work|maintenance task|board|card_id|claim|effort_hours|priority
archives|archive_search|restore_snapshot|snapshot|collection|snapshot_id|restore|files|compression
clinic_sim|locate_microscopes|book_instrument|microscope|lab|instrument_id|book|free_hours|lens
maps|find_pathways|path_conditions|hiking trail|park|trail_id|check conditions for|distance_km|surface
retail|search_listings|inspect_item|backpack|brand|listing_no|inspect|weight_grams|color
volunteer|lookup_shifts|join_shift|volunteer shift|festival|shift_id|join|hours|team
science|search_trials|trial_readout|materials test|batch|trial|read measurements for|sample_count|temperature
""",
    "dev": """
packaging|resolve_packages|read_manifest|software release|repository|build_tag|inspect the manifest of|dependencies|platform
aquarium|tanks_by_zone|probe_water|aquarium tank|zone_name|tank_id|test the water in|litres|species
workshop|list_lessons|enroll_in_class|woodworking class|instructor|slot|enroll in|duration_minutes|skill
docs|match_reports|read_appendix|research report|author|document_ref|retrieve the appendix of|tables|series
bicycle|nearby_bikes|rent_bike|touring bike|dock|cycle_id|rent|range_km|frame
fruit|search_orchards|inspect_crop|orchard|village|orchard_key|check the harvest for|trees|cultivar
runtime|filter_jobs|inspect_trace|compute job|workload|trace_key|fetch the execution trace of|runtime_ms|stage
museum|search_tours|hold_ticket|guided tour|gallery|tour_code|hold a ticket for|capacity|guide
fleet|find_vans|read_odometer|cargo van|depot|registration|read the odometer of|kilometers|fuel
pottery|match_clays|sample_clay|clay mixture|supplier|blend_id|sample|shrink_percent|texture
""",
    "confirm": """
media|locate_tracks|fetch_transcript|podcast episode|network|episode_key|retrieve the transcript for|seconds|host
datastore|locate_tables|get_schema|database table|namespace|table_ref|inspect the schema of|columns|primary_field
camping|match_sites|reserve_pitch|campsite|reserve|pitch_no|reserve|area_m2|shade
theater|find_rehearsals|join_cast|rehearsal|production|session_code|join|actors|director
tracks|lookup_trains|check_platform|train service|destination|train_code|locate the platform for|minutes|concourse
botany|match_specimens|view_record|preserved plant|expedition|specimen|open the record for|leaves|genus
compiler|discover_targets|report_warnings|compilation target|workspace|target_key|list warnings for|warnings|toolchain
printing|find_printers|inspect_cartridge|laser printer|office|printer_ref|check toner for|toner_percent|cartridge
observatory|locate_fields|inspect_scan|sky survey|constellation|scan_ref|inspect|exposures|filter
recycling|search_centers|schedule_dropoff|collection center|borough|center_id|schedule a dropoff at|slots_free|category
"""
}
FAMILIES = {key: [line.split("|") for line in group.strip().splitlines()] for key, group in FAMILIES.items()}
FIRST = {
    "train": [
        "I need to {op} the {item} for {label}. Find it first and use the {which} one. {retry} Tell me the outcome.",
        "Could you look up {label} and {op} its {which} {item}? {retry} Include the identifier in your reply.",
        "Find the {item} under {label}. Use the {which} match to {op} it. {retry} Keep the reply short.",
        "Please {op} the {which} {item} listed under {label}. Check the result before reporting back. {retry}",
        "Use the tools to locate {label}'s {item}, then {op} the {which} entry. {retry} Please give a concise summary.",
        "Help with a {item} in {label}. First identify the {which} one. Then {op} that entry and let me know how it went. {retry}",
        "Using the {label} listing, {op} the {which} {item}. {retry} Reply with the result and the reference number.",
        "My request is to {op} the {which} {item}. The search term is {label}. {retry} What did you find?",
    ],
    "dev": [
        "For {label}, work out which {item} is {which} and {op} that choice. {retry} State the result in one sentence.",
        "Check the entries for {label}. I want you to {op} its {which} {item}. {retry} Include the returned details.",
        "Can you {op} the {which} {item} using the catalog for {label}? {retry} Summarize what happened.",
        "Look under {label} for the {which} {item} and {op} it. {retry} Which identifier did you use and what was returned?",
    ],
    "confirm": [
        "My goal is to {op} one {item} from {label}. Pick the {which} record. {retry} Confirm the result.",
        "Identify the {which} {item} at {label}, then {op} the selected record. {retry} Give me a short update.",
        "Please use the {label} directory to {op} its {which} {item}. {retry} Mention the chosen entry.",
        "From {label} select the {which} {item}. Would you {op} it on my behalf? {retry} Report the outcome.",
    ]
}
SECOND = {
    "train": [
        "What was the {metric} for the entry you used? Just give the number.",
        "Now {op} the other entry as well. What are the two {metric} figures?",
        "Use the results you have to compare the two references. Which has the larger {metric} and by how much?",
        "Can you put the selected identifier and {metric} into a small JSON object? No more calls.",
        "Please look up {other} this time and {op} the active record there.",
        "Put the {metric} values in ascending order. Do not repeat the operation.",
    ],
    "dev": [
        "Using those results, give me the sum of the two {metric} values.",
        "Now do the same for the alternate listing, then compare the {metric} of both.",
        "Write a two-line summary that names the reference and {metric} for each match.",
        "I need the active match under {other} too. Can you {op} that one?",
    ],
    "confirm": [
        "How far apart are the returned {metric} quantities? Show the arithmetic.",
        "Please {op} the second choice too. Return both identifiers with their {metric}.",
        "Report the higher {metric} along with its corresponding reference, using what you learned.",
        "Repeat the procedure at {other}, choosing its active entry instead.",
    ]
}
PREFIX = "Bay Bright Cloud Cove Clear Elm Gold Gray Jade Juniper Lake Maple Moss Pine Reed Sand Sky Stone Summer Vale Wind".split()
SUFFIX = "Aster Bend Brook Dale Field Gate Glen Heath Hill Key Mill Oak Park Pass Point Port Rock Run Spring View Walk".split()


def parse(text):
    return [dict(name=name.strip(), arguments={k: v.strip() for k, v in PARAM.findall(body)})
            for name, body in CALL.findall(text)]


def function(name, description, field, details):
    params = {"type": "object", "properties": {field: {"type": "string", "description": details}},
              "required": [field]}
    return {"type": "function", "function": dict(name=name, description=description, parameters=params)}


@dataclasses.dataclass
class World:
    split: str
    index: int

    def __post_init__(self):
        rng = random.Random(f"dory-tool-v1/{self.split}/{self.index}")
        families = FAMILIES[self.split]
        row, self.family_id = divmod(self.index, len(families))
        (self.family, self.lookup, self.action, item, self.label_key, self.id_key, op,
         self.metric, extra) = families[self.family_id]
        self.id = f"{self.split}-{self.family}-{row:04d}"
        self.tools = [
            function(self.lookup, f"Find matching {item} records by {self.label_key}. Returns references and availability.",
                     self.label_key, f"The exact {self.label_key} to look up."),
            function(self.action, f"{op.capitalize()} one {item} using the reference returned by {self.lookup}.",
                     self.id_key, f"The {self.id_key} value from a matching entry.")
        ]
        rng.shuffle(self.tools)
        lhs = (row * 37 + self.family_id * 13) % (len(PREFIX) * len(SUFFIX))
        self.labels = [PREFIX[lhs // len(SUFFIX)] + " " + SUFFIX[lhs % len(SUFFIX)] + " " + str(rng.randrange(11, 999)),
                       rng.choice(PREFIX) + " " + rng.choice(SUFFIX) + " " + str(rng.randrange(11, 999))]
        self.mode = (row + self.family_id) % 4
        self.retry = self.mode == 2
        self.rows, self.results = {}, {}
        prefix = "".join(rng.choices("ABCDEFGHJKLMNPRSTWY", k=rng.choice([1, 2, 3])))
        for label in self.labels:
            entries = []
            high, low = sorted(rng.sample(range(8, 96), 2), reverse=True)
            for i in range(2):
                code = prefix + rng.choice(["-", "_", ""]) + str(rng.randint(1000, 99999))
                assert code not in self.results
                fields = [(self.id_key, code), ("status", ["active", "alternate"][i]),
                          (extra, rng.choice(["A", "B", "C", "D"]) + str(rng.randint(1, 15)))]
                fields.append((self.metric, [high, low][i ^ (row % 2)]))
                rng.shuffle(fields)
                entries.append(dict(fields))
                result = {self.id_key: code, "ok": True, self.metric: [high, low][i ^ (row % 2)]}
                self.results[code] = result
            rng.shuffle(entries)
            self.rows[label] = entries
        self.chosen = "alternate" if self.mode == 1 else "active"
        first = {e["status"]: e[self.id_key] for e in self.rows[self.labels[0]]}
        self.blocked = first["active"] if self.retry else None
        primary = first["alternate"] if self.retry else first[self.chosen]
        template = rng.randrange(len(FIRST[self.split]))
        follow = (row + self.family_id * 3) % len(SECOND[self.split])
        if follow == 1 and (self.chosen == "alternate" or self.retry):
            follow = 0
        self.expected = [primary]
        if "other" in SECOND[self.split][follow]:
            self.expected.append(next(e[self.id_key] for e in self.rows[self.labels[1]] if e["status"] == "active"))
        elif follow == 1:
            self.expected.append(first["active" if self.chosen == "alternate" else "alternate"])
        self.done, self.attempts = [], []
        self.errors = 0
        fallback = "If it fails, try the alternate entry instead." if self.retry else ""
        values = dict(op=op, item=item, label=self.labels[0], which=self.chosen, retry=fallback,
                      metric=self.metric.replace("_", " "), other=self.labels[1])
        self.questions = [" ".join(t.format(**values).split()) for t in
                          [FIRST[self.split][template], SECOND[self.split][follow]]]
        # Include a minority of larger, naturalistic records for long-context coverage.
        self.extended = ((self.family_id + row * 3) % 10 == 0)
        self.metadata = []
        if self.extended:
            for i in range(40):
                self.metadata.append(dict(day=i + 1, count=rng.randint(10, 700),
                                          group=rng.choice(PREFIX), unit=rng.choice(SUFFIX)))
        self.indented = rng.choice([True, False])

    def call(self, call):
        name, kw = call["name"], call["arguments"]
        if name == self.lookup and set(kw) == {self.label_key} and kw[self.label_key] in self.rows:
            reply = {"matches": self.rows[kw[self.label_key]]}
            if self.metadata and not self.attempts:
                reply["historical_activity"] = self.metadata
        elif name == self.action and set(kw) == {self.id_key} and kw[self.id_key] in self.results:
            code = kw[self.id_key]
            self.attempts.append(code)
            if code == self.blocked:
                reply = {"error": "This entry just became unavailable. Choose the alternate match."}
            else:
                self.done.append(code)
                reply = self.results[code]
        else:
            reply = {"error": "Unknown function, field or value. Check the supplied identifiers."}
        self.errors += int("error" in reply)
        return json.dumps(reply, indent=2 if self.indented and not self.metadata else None)

    def summary(self):
        return dict(done=self.done, attempts=self.attempts, errors=self.errors,
                    primary_ok=self.expected[0] in self.done, mode=self.mode, extended=self.extended)


def ordinary(words, split, index, direct=False):
    q = (HERE / f"{split}.txt").read_text(encoding="utf8").splitlines()[index]
    ending = "<think></think>" if direct else "<think>\n"
    text = chat.START + "user\n" + q + chat.END + chat.START + "assistant\n" + ending
    return words.ids(text)


def audit():
    import itertools
    def normalized(text):
        return re.sub(r"\d+", "#", " ".join(text.lower().split()))
    tools, names, templates, prompts = {}, {}, {}, {}
    for split in FAMILIES:
        worlds = [World(split, i) for i in range(1200 if split == "train" else 40)]
        tools[split] = {x for f in FAMILIES[split] for x in f[1:3]}
        names[split] = {f[0] for f in FAMILIES[split]}
        templates[split] = {normalized(q) for q in FIRST[split] + SECOND[split]}
        prompts[split] = {normalized(q.questions[0]) for q in worlds}
        assert len({q.id for q in worlds}) == len(worlds) == len(prompts[split])
        print(split, len(tools[split]), "functions,", len(worlds), "tasks,", len(prompts[split]), "unique normalized initial requests")
        for family in FAMILIES[split]:
            assert len(family) == 9
    for a, b in itertools.combinations(FAMILIES, 2):
        for group in [tools, names, templates, prompts]:
            assert not group[a].intersection(group[b])
    print("split checks passed")


if __name__ == "__main__":
    audit()
