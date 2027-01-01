"""Separate transfer probes with unfamiliar workflows and two-argument tools. All data are synthetic."""
import json
import random
from scenarios import FAMILIES, chat


def describe(name, desc, fields):
    props = {field: dict(type="string", description=detail) for field,detail in fields}
    return dict(type="function", function=dict(name=name, description=desc,
                parameters=dict(type="object", properties=props, required=list(props))))


class Transfer:
    def __init__(self, index):
        self.family = ["calendar", "mock_editor", "picking", "energy"][index % 4]
        self.id = f"transfer-{self.family}-{index//4}"
        self.writes, self.errors, self.seen = [], 0, []
        rng = random.Random(f"dory-transfer-v1-{index}")
        i = index//4
        if self.family == "calendar":
            self.names = rng.sample(["Tara", "Riley", "Zoe", "Amir", "Ruth", "Omar", "Nate", "Noah"], 2)
            self.day = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"][i]
            hrs = sorted(rng.sample(["09", "10", "11", "13", "14", "15", "16", "17"], 4))
            self.slots = {self.names[0]: [hrs[0], hrs[1], hrs[3]], self.names[1]: hrs[1:]}
            self.tools = [
                describe("free_hours", "List whole hours available to one person.",
                         [("person","Given name"),("day","Weekday")]),
                describe("pencil_in", "Make a provisional one-hour appointment for this pair.",
                         [("day","Weekday"),("hour","Two digits in 24-hour time")]),
                describe("release_time", "Cancel one provisional appointment.",
                         [("day","Weekday"),("hour","Two-digit start hour")])]
            self.questions = [
                f"Find the earliest hour {self.names[0]} and {self.names[1]} both have free on {self.day}. "
                "Make a one-hour provisional appointment and tell me the time.",
                "I need the latest common hour instead. Cancel the old slot before scheduling the new one."]
        elif self.family == "mock_editor":
            self.unit = ["exporter","monitor","scheduler","renderer","sorter"][i]
            self.key = ["columns","sample_count","interval","tile_width","limit"][i]
            self.number = rng.randint(21,87)
            self.values = {self.unit: {self.key: self.number, "format": "basic", "log_level": "info"}}
            self.tools = [
                describe("open_preferences", "Read one component's simulated settings.", [("component","Component name")]),
                describe("revise_setting", "Change one mock setting. The value is supplied as text.",
                         [("component","Component name"),("key","Setting name"),("new_value","New value as text")]),
                describe("validate_preferences", "Report whether the current mock settings are valid.",
                         [("component","Component name")])]
            self.questions = [
                f"Check {self.unit}'s current {self.key} setting. Increase it by 3, validate the change, and keep all other settings as they were.",
                "Now restore the original value and show me the final settings in JSON."]
        elif self.family == "picking":
            self.items = rng.sample(["clips","corks","hooks","pins","caps","rings","beads","screws"], 2)
            self.requested = rng.randint(12,27)
            self.stock = {item: {b:rng.randint(5,10) for b in ["NW","NE","SW","SE"]} for item in self.items}
            self.tools = [
                describe("count_bins", "List available units for an item in every bin.", [("item","Plural item name")]),
                describe("pick_units", "Take a quantity of one item from one bin.",
                         [("item","Plural item name"),("bin","Two-letter bin"),("quantity","Whole number as a string")])]
            self.questions = [
                f"Without moving anything yet, check stock levels for {self.items[0]} and {self.items[1]}. "
                f"Report whether each has at least {self.requested} available in total.",
                f"Take exactly 11 {self.items[0]} using the fullest bins first. Tell me which bins supplied them."]
        else:
            self.site = ["Ibis","Tern","Robin","Swift","Finch"][i]
            self.readings = {part:[rng.randint(4,42) for _ in range(12)] for part in ["am","pm"]}
            self.tools = [
                describe("usage_by_hour", "List the twelve hourly kWh readings for one half-day.",
                         [("site","Site name"),("part","am or pm")]),
                describe("record_peak", "Record the largest hourly kWh value for an entire day.",
                         [("site","Site name"),("value","Integer kWh as text")])]
            self.questions = [
                f"Compare morning and afternoon electricity use at {self.site}. Get both halves and give the peak for each half.",
                "Log just the larger peak. How many observations in the two halves matched it?"]
        rng.shuffle(self.tools)

    def call(self, call):
        name, args = call["name"], call["arguments"]
        self.seen.append(name)
        try:
            reply = self.apply(name,args)
        except (KeyError, TypeError, ValueError):
            reply = {"error":"Check the names, units and argument values."}
            self.errors += 1
        return json.dumps(reply)

    def apply(self, name, args):
        allowed = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in self.tools}
        if set(allowed[name]) != set(args):
            raise ValueError()
        if self.family == "calendar":
            if args["day"] != self.day:
                raise ValueError()
            if name == "free_hours":
                return dict(available=self.slots[args["person"]])
            when = args["hour"]
            if name == "release_time":
                self.writes.remove(when)
            elif all(when in v for v in self.slots.values()) and when not in self.writes:
                self.writes.append(when)
            else:
                raise ValueError()
            return dict(scheduled=self.writes)
        if self.family == "mock_editor":
            data = self.values[args["component"]]
            if name == "open_preferences":
                return data
            if name == "validate_preferences":
                return dict(valid=isinstance(data[self.key],int) and data[self.key]>0)
            if args["key"] != self.key:
                raise ValueError()
            data[self.key] = int(args["new_value"])
            self.writes.append(data[self.key])
            return dict(saved=True)
        if self.family == "picking":
            bins = self.stock[args["item"]]
            if name == "count_bins":
                return bins
            n = int(args["quantity"])
            if not 0 < n <= bins[args["bin"]]:
                raise ValueError()
            bins[args["bin"]] -= n
            self.writes.append(dict(args))
            return dict(picked=n, remaining=bins[args["bin"]])
        if self.family == "energy":
            if args["site"] != self.site:
                raise ValueError()
            if name == "usage_by_hour":
                return dict(kWh=self.readings[args["part"]])
            self.writes.append(int(args["value"]))
            return dict(logged=self.writes[-1])
        raise ValueError()

    def summary(self):
        return dict(state=self.writes, names=self.seen, errors=self.errors)


if __name__ == "__main__":
    training = {x for rows in FAMILIES.values() for f in rows for x in f[1:3]}
    w = chat.Words()
    for i in range(20):
        t = Transfer(i)
        assert all(tool["function"]["name"] not in training for tool in t.tools)
        assert len(w.ids(chat.render([dict(role="user", content=t.questions[0])],t.tools))) < 1024
        assert "error" in t.call(dict(name="missing",arguments={}))
    print("20 separate transfer probes ready")
