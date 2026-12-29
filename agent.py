import ast
import json
import re
from difflib import get_close_matches

from ai2thor.controller import Controller

from .actions import PRIMITIVE_ARITY, _norm, format_action, parse_action, parse_primitive_call
from .executor import LowLevelPlanner
from .observation import placement_span, strip_requirement
from .prompts.planner import EXAMPLES, POUR_EXAMPLE, PRIMITIVES
from .semantics import (
    BREAK_OUTPUT_TYPES,
    CAPABILITIES,
    HELD_ITEM_ACTIONS,
    RELEASE_ACTIONS,
    SLICE_OUTPUT_TYPES,
    already_filled,
    temporal_object_capabilities,
    validate_repair_inventory,
)


def opening_space(name, objects, words):
    """Find substantial obstructions on the object's own work surface."""
    item = next(o for o in objects if o["objectType"] == name)
    parents = item.get("parentReceptacles") or []
    if len(parents) != 1 or not item.get("pickupable") or not words.intersection({"put", "place", "move"}):
        return ""

    def span(o):
        size = (o.get("axisAlignedBoundingBox") or {}).get("size") or {}
        return sorted((size.get("x", 0), size.get("z", 0)))

    def area(o):
        width, depth = span(o)
        return width * depth

    footprint = area(item)
    other = [
        o
        for o in objects
        if parents[0] in (o.get("parentReceptacles") or [])
        and o.get("pickupable")
        and o["objectType"].casefold() not in words
        and area(o) >= footprint > 0
    ]
    if len(other) != 1:
        return ""
    occupant = other[0]["objectType"]
    site = parents[0].split("|")[0]
    if (
        sum(o["objectType"] == occupant for o in objects) != 1
        or other[0].get("isToggled")
        or other[0].get("isFilledWithLiquid")
        or other[0].get("receptacleObjectIds")
    ):
        return ""
    supports = [
        o
        for o in objects
        if o.get("receptacle")
        and not o.get("pickupable")
        and not o.get("openable")
        and o["objectType"] not in ("Floor", site)
        and all(a > b for a, b in zip(span(o), span(other[0])))
    ]
    if not supports:
        return ""
    surface = max(supports, key=area)
    spare = surface["objectType"]
    if sum(o["objectType"] == spare for o in objects) != 1:
        return ""
    condition = " and is dirty" if surface.get("isDirty") else ""
    return (
        f"\n# Opening {name} on {site} takes space currently occupied by {occupant}. "
        f"{spare} has room for {occupant}{condition}. "
        f"To reposition {name} on {site}, use pick and put."
    )


class Agent:
    """Translate a household instruction into actions and state checks."""

    def __init__(self, env: Controller, wrapper, client, *, long_horizon=False):
        self.env = env
        self.wrapper = wrapper
        self.executor = wrapper.executor if wrapper is not None else LowLevelPlanner(env)
        self.long_horizon = long_horizon
        self.client = client
        metadata = self.env.last_event.metadata
        self.objs = sorted({obj["objectType"] for obj in metadata["objects"]})

        self.sys_prompt = "\nfrom actions import " + ", ".join(PRIMITIVE_ARITY)
        self.sys_prompt += "\n" + PRIMITIVES
        self.sys_prompt += f"\nobjects: list = {self.objs}"
        by_id = {obj["objectId"]: obj for obj in metadata["objects"]}
        self.initial_scene_state = []
        for obj in metadata["objects"]:
            row = {
                "type": obj["objectType"],
                "parents": [
                    by_id[p]["objectType"] for p in (obj.get("parentReceptacles") or []) if p in by_id
                ],
            }
            if obj.get("openable"):
                row["isOpen"] = obj.get("isOpen")
            if obj.get("toggleable"):
                row["isToggled"] = obj.get("isToggled")
            if obj.get("dirtyable") and obj.get("isDirty"):
                row["isDirty"] = True
            if obj.get("controlledObjects"):
                row["controls"] = sorted(
                    {by_id[i]["objectType"] for i in obj["controlledObjects"] if i in by_id}
                )
            if row not in self.initial_scene_state:
                self.initial_scene_state.append(row)
        capabilities = {
            obj["objectType"]: [key for key in ("pickupable", "sliceable", "breakable") if obj.get(key)]
            for obj in metadata["objects"]
        }
        self.sys_prompt += "\n# Objects supporting each state operation in this scene: " + json.dumps(
            {
                ops: sorted({o["objectType"] for o in metadata["objects"] if o.get(field)})
                for ops, field in [
                    ("clean/dirty", "dirtyable"),
                    ("fillLiquid/emptyLiquid", "canFillWithLiquid"),
                    ("turn_on/turn_off", "toggleable"),
                    ("cook", "cookable"),
                ]
            }
        )
        expanded = temporal_object_capabilities(capabilities)
        products = set(expanded) - set(self.objs)
        self.product_capabilities = {name: expanded[name] for name in sorted(products)}
        if self.product_capabilities:
            self.sys_prompt += "\n# Native products available after preparation: " + json.dumps(
                self.product_capabilities
            )
        slice_outputs = {
            name: SLICE_OUTPUT_TYPES[name.casefold()]
            for name in self.objs
            if name.casefold() in SLICE_OUTPUT_TYPES and "sliceable" in capabilities[name]
        }
        self.sys_prompt += (
            "\n# Arguments use the available object names. Native slicing output types: "
            + json.dumps(slice_outputs)
        )
        self.sys_prompt += "\n# A state check can use assert('object' in 'container') or assert('object' is 'state'), followed by an inline recovery such as else: open('container')."

        self.sys_prompt += "\n# The initial state identifies each item's parent container. To access an item in a closed container, find the item, open its parent, and find the item again before interacting with it. The examples illustrate flat programs with primitive calls and optional assert/else recovery."

        self.step_results = []
        self.plan_steps = []
        self.generated_plan = ""

    def plan(self, instruction: str, *, feedback="") -> str:
        self._instruction = instruction = strip_requirement(instruction)
        terms = set(re.findall("[a-z]+", instruction.lower()))
        candidates = set(self.objs) | self.product_capabilities.keys()

        def score(key):
            demo = EXAMPLES[key]
            names = set(re.findall(r"'([A-Z]\w*)'", demo))
            words = set(key.split("_")) | {x.lower() for x in names}
            return len(words & terms), -len(names - candidates), -len(demo)

        keys = sorted(EXAMPLES, key=score, reverse=True)[:2]
        if "pour" in terms:
            other = next(key for key in keys if key != "fill_and_transfer_water")
            examples = POUR_EXAMPLE + "\n" + EXAMPLES[other]
        else:
            examples = "\n".join(EXAMPLES[k] for k in keys)
        scene = []
        for row in self.initial_scene_state:
            facts = list(row["parents"])
            if "isOpen" in row:
                facts.append("open" if row["isOpen"] else "closed")
            if "isToggled" in row:
                facts.append("on" if row["isToggled"] else "off")
            if "controls" in row:
                facts.append("controls " + ", ".join(row["controls"]))
            if facts:
                scene.append(row["type"] + " (" + ", ".join(facts) + ")")
        for obj in self.env.last_event.metadata["objects"]:
            if obj.get("isFilledWithLiquid"):
                scene.append(obj["objectType"] + " contains " + (obj.get("fillLiquid") or "liquid"))
        system = self.sys_prompt + "\n" + examples
        prompt = (
            "Initial locations and states: "
            + ", ".join(scene)
            + "\nTask: "
            + instruction
            + "\nReturn a flat def task(): program with one literal call per line. "
            "Follow each requested action in order and keep the specified objects and final states. "
            "Use the shortest sequence that completes the task. "
            "The simulator supplies materials for fillLiquid, clean, dirty and cook. "
            "For pouring, pick up the source, fill it with the requested liquid, then find the receiver and pour. "
            "The source stays in hand. Use put to transfer the object itself. "
            "When asked to drop or throw something, that action releases the held item."
        )
        if "pour" in terms:
            prompt += " To move the filled receiver, set down the source and pick up the receiver first."
        if self.long_horizon:
            prompt += self._workspace_context(terms)
        if feedback:
            prompt += f"\nPrevious program:\n{self.generated_plan}\nExecution feedback: {feedback}\nReturn the corrected task function."
        return self.client.chat("planner", prompt, system)

    def _workspace_context(self, words):
        objects = self.env.last_event.metadata["objects"]
        instruction = self._instruction
        prompt = ""
        if words.intersection({"slice", "slicing", "cut"}):
            ingredients = [
                r
                for r in self.initial_scene_state
                if r["type"].casefold() in words
                and r["type"].casefold() in SLICE_OUTPUT_TYPES
                and r.get("parents")
            ]
            if ingredients:
                prompt += (
                    "\n# Slice ingredients in place on a worktop or table. Move them from storage "
                    "or washing areas to a worktop first. Their starting locations are "
                    + json.dumps(ingredients)
                )
        if re.search(r"\b(?:in|into)\b", instruction, re.I):
            for fixture in objects:
                if not fixture.get("receptacle") or fixture["objectType"].casefold() not in words:
                    continue
                inside = {
                    o["objectType"]
                    for o in objects
                    if o.get("receptacle") and o["objectId"].startswith(fixture["objectId"] + "|")
                }
                if len(inside) == 1:
                    prompt += (
                        f"\n# {fixture['objectType']} has an outer surface and a receiving interior "
                        f"named {inside.pop()}. Use the interior for placement inside the fixture."
                    )
        if re.search(r"\b(simultaneously|meanwhile|at the same time)\b", instruction, re.I):
            prompt += (
                "\n# Simultaneous activities share a time interval. Start the lasting states "
                "with turn_on and open before one-step work such as clean. For example, "
                "to wipe a table with the window open and the fan running, start the fan, "
                "open the window and then wipe the table."
            )
        for obj in objects:
            if not (
                obj.get("pickupable") and obj.get("receptacle") and obj["objectType"].casefold() in words
            ):
                continue
            supports = {p for p in obj.get("parentReceptacles") or [] if p.split("|")[0].casefold() in words}
            controls = {
                o["objectType"] for o in objects if supports.intersection(o.get("controlledObjects") or [])
            }
            if (
                len(controls) == len(supports) == 1
                and sum(o["objectType"] == obj["objectType"] for o in objects) == 1
            ):
                prompt += (
                    f"\n# {obj['objectType']} is already on {supports.pop().split('|')[0]}, operated by "
                    f"{controls.pop()}. Loose contents can slip out during transport. "
                    "For a requested placement, position the empty vessel once with pick "
                    "and put before loading it."
                )
        if "open" in words:
            for item in self.initial_scene_state:
                name = item["type"]
                if (
                    "isOpen" in item
                    and name.casefold() in words
                    and len(item["parents"]) == 1
                    and item["parents"][0].casefold() in words
                    and sum(o["objectType"] == name for o in objects) == 1
                ):
                    workspace = opening_space(name, objects, words)
                    prompt += workspace or (
                        f"\n# {name} already rests on {item['parents'][0]}. Opening it expands its "
                        "footprint. A requested placement on the same surface is a transfer. "
                        "Open the item on its support, fold it for transport and use pick and put "
                        "to carry out the placement."
                    )
        if words.intersection({"pour", "pouring", "fill", "filling"}):
            storage = {o["objectType"] for o in objects if o.get("openable") and o.get("receptacle")}
            fillable = {
                o["objectType"]
                for o in objects
                if o.get("canFillWithLiquid") and o["objectType"].casefold() in words
            }
            stored = sorted(
                {
                    s["type"]
                    for s in self.initial_scene_state
                    if s["type"] in fillable and storage.intersection(s["parents"])
                }
            )
            if stored:
                prompt += (
                    "\n# Containers in storage: "
                    + ", ".join(stored)
                    + ". Open the enclosing container before taking out its contents."
                )
                if "dirty" in words and any(
                    o.get("dirtyable") and o.get("pickupable") and o["objectType"] in stored for o in objects
                ):
                    prompt += (
                        "\n# DirtyObject requires a visible target. Move the item from enclosed storage "
                        "to an open work surface before applying dirt."
                    )
        if "drop" in words:
            prompt += (
                "\n# drop() releases the item at the current hand position. For a named drop site, "
                "use find on that site with each item in hand just before release."
            )
        if words.intersection({"stove", "burner", "stoveburner", "stovetop"}) and "cook" in words:
            cookware = []
            for obj in objects:
                size = (obj.get("axisAlignedBoundingBox") or {}).get("size") or {}
                if obj["objectType"] in {"Pan", "Pot"} and all(k in size for k in "xyz"):
                    cookware.append(
                        dict(
                            type=obj["objectType"],
                            height_cm=round(100 * size["y"]),
                            span_cm=round(100 * max(size["x"], size["z"])),
                            holds_liquid=bool(obj.get("canFillWithLiquid")),
                        )
                    )
            if cookware:
                prompt += "\n# Available cookware dimensions include the handles: " + json.dumps(cookware)
                vessel = "the cooking vessel"
                deep = [c for c in cookware if c["holds_liquid"]]
                if deep and not any(c["type"].casefold() in words for c in cookware):
                    vessel = max(deep, key=lambda c: c["height_cm"])["type"]
                    prompt += f". The deepest liquid-holding vessel for loose ingredients is {vessel}."
                prompt += (
                    " Position the selected vessel on a clear burner before loading it. "
                    "The active burner heats the contents in place. The cook command calls "
                    "CookObject separately and accepts only cookable types."
                )
                recipe = re.split(r"[,;]|\b(?:then|and)\b", instruction.casefold().partition("cook")[2])[0]
                ingredients = set(re.findall(r"[a-z]+", recipe))
                for obj in objects:
                    name = obj["objectType"]
                    product = SLICE_OUTPUT_TYPES.get(name.casefold())
                    if (
                        product not in self.product_capabilities
                        or name.casefold() not in ingredients
                        or not obj.get("sliceable")
                    ):
                        continue
                    if (
                        obj.get("breakable")
                        and BREAK_OUTPUT_TYPES.get(name.casefold()) == product
                        and "cookable" in self.product_capabilities.get(product, ())
                    ):
                        prompt += (
                            f" Transform {name} inside {vessel}. Put it there and use break('{name}') "
                            f"so {vessel} catches the cookable {product}."
                        )
                    elif not obj.get("cookable") and "cookable" not in self.product_capabilities.get(
                        product, ()
                    ):
                        prompt += (
                            f" For {name}, transfer a prepared {product} piece into {vessel}. "
                            "The burner changes its temperature through contact."
                        )
                    ingredients.discard(name.casefold())
        return prompt

    def check_assert(self, check_type: str, obj1: str, obj2: str | None = None) -> bool:
        metadata = self.env.last_event.metadata
        executor = self.executor

        def resolve(name):
            return executor.get_obj_id_from_name(*executor.object_reference(name))[1]

        obj = resolve(obj1.strip())
        if obj is None:
            return False
        value = (obj2 or "").strip().lower()
        value = {"isopen": "open", "istoggled": "on"}.get(value, value)
        states = {
            "open": ("isOpen", True),
            "opened": ("isOpen", True),
            "close": ("isOpen", False),
            "closed": ("isOpen", False),
            "on": ("isToggled", True),
            "switchon": ("isToggled", True),
            "off": ("isToggled", False),
            "switchoff": ("isToggled", False),
        }
        if check_type.lower() == "in" and value in states:
            check_type = "is"
        if check_type.lower() == "in":
            if value == "hands":
                return any(o["objectId"] == obj["objectId"] for o in metadata["inventoryObjects"])
            parent = resolve(obj2.strip())
            return bool(parent and parent["objectId"] in (obj.get("parentReceptacles") or []))
        if check_type.lower() == "is":
            if value in {"cooked", "iscooked"}:
                return obj.get("cookable") is True and obj.get("isCooked") is True
            if value in states:
                field, expected = states[value]
                capability = "openable" if field == "isOpen" else "toggleable"
                return obj.get(capability) is not False and obj.get(field) is expected
        return False

    @staticmethod
    def _program_steps(plan):
        """Validate the complete flat program before any primitive is executed."""
        blocks = re.findall(r"^\s*```(?:python)?\s*\n(.*?)^\s*```\s*$", plan, re.M | re.S)
        if len(blocks) == 1:
            plan = blocks[0]
        steps = []
        function_seen = False
        assertion = re.compile(
            r"assert\s*\(\s*(?P<obj1>'.*?'|\".*?\")\s*(?P<type>is|in|'is'|'in')\s*(?P<obj2>'.*?'|\".*?\")\s*\)"
        )
        for line in plan.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line in {"```", "```python"}:
                continue
            if re.fullmatch(r"def \w+\(\):", line):
                if function_seen or steps:
                    raise ValueError("Expected one flat task function")
                function_seen = True
                continue
            if line.startswith("from actions import "):
                names = (s.strip() for s in line[len("from actions import ") :].split(","))
                if any(
                    not name.isidentifier() or parse_action(name)["action"] not in PRIMITIVE_ARITY
                    for name in names
                ):
                    raise ValueError("Unsupported actions import")
                continue  # declarations are parsed, never imported or executed
            if re.match(r"objects\s*(?::|=)", line):
                try:
                    declarations = ast.parse(line).body
                except SyntaxError as exc:
                    raise ValueError("Invalid object declaration") from exc
                if len(declarations) != 1:
                    raise ValueError("Expected one literal object declaration")
                declaration = declarations[0]
                target = (
                    declaration.target
                    if isinstance(declaration, ast.AnnAssign)
                    else declaration.targets[0]
                    if isinstance(declaration, ast.Assign) and len(declaration.targets) == 1
                    else None
                )
                if (
                    not isinstance(target, ast.Name)
                    or target.id != "objects"
                    or not isinstance(declaration.value, ast.List)
                    or any(
                        not isinstance(x, ast.Constant) or not isinstance(x.value, str)
                        for x in declaration.value.elts
                    )
                ):
                    raise ValueError("Object declaration requires a literal list of names")
                continue  # The live simulator vocabulary remains authoritative.
            match = assertion.match(line)
            if match:
                check = [match.group(g).strip("'\"") for g in ("obj1", "type", "obj2")]
                tail = line[match.end() :].strip()
                recovery = None
                if tail and not tail.startswith("#"):
                    prefix = re.match(r"^(?:else\s*:\s*|else\s+|or\s+|,\s*)", tail)
                    if not prefix:
                        raise ValueError("Unexpected text after assertion")
                    recovery = parse_primitive_call(tail[prefix.end() :].strip())
                    if tail.startswith(","):
                        call = parse_action(recovery)
                        goal = {"open": "open", "close": "closed", "turn_on": "on", "turn_off": "off"}.get(
                            call["action"]
                        )
                        states = ("open", "closed") if goal in ("open", "closed") else ("on", "off")
                        if (
                            not goal
                            or check[1] != "is"
                            or check[0] != call["object"]
                            or check[2] not in states
                        ):
                            raise ValueError(
                                "The state check and recovery must refer to the same object and property"
                            )
                        check[2] = goal
                steps.append(("assert", check, recovery))
            elif line.startswith("else:"):
                if not steps or steps[-1][0] != "assert" or steps[-1][2] is not None:
                    raise ValueError("Recovery requires an immediately preceding assertion")
                kind, args, _ = steps.pop()
                steps.append((kind, args, parse_primitive_call(line[5:].strip())))
            else:
                steps.append(("action", parse_primitive_call(line), None))
        if not steps:
            raise ValueError("Planner returned no executable steps")
        return steps

    def _prepare_steps(self, plan):
        steps = self._program_steps(plan)
        names = set(self.objs) | self.product_capabilities.keys()
        known = {name.casefold() for name in names}
        explicit_pick = re.search(r"\b(pick|grab|lift|take)\b", self._instruction, re.I)
        words = set(re.findall("[a-z]+", self._instruction.lower()))
        use_break = "break" in words and not {"slice", "cut"} & words
        for i, current in enumerate(steps):
            if current[0] != "action":
                continue
            action = parse_action(current[1])
            name = action["object"]
            if use_break and action["action"] == "slice":
                product = BREAK_OUTPUT_TYPES.get(_norm(name))
                if product and product == SLICE_OUTPUT_TYPES.get(_norm(name)):
                    action["action"] = "break"
                    steps[i] = ("action", format_action(action), None)
            if not i or steps[i - 1][0] != "action":
                continue
            prev = steps[i - 1]
            if (
                prev[1].startswith("find ")
                and name
                and name.isalpha()
                and name.casefold() not in known
                and action["action"] != "find"
            ):
                close = get_close_matches(name, sorted(names), n=2, cutoff=0.8)
                if close == [prev[1][5:]]:
                    action["object"] = close[0]
                    steps[i] = ("action", format_action(action), None)
            if action["action"] == "pick" and not explicit_pick and prev[1].startswith("fillLiquid "):
                if parse_action(prev[1])["object"] == name:
                    steps[i - 1 : i + 1] = current, prev
            # Transforming a held object can invalidate its ID before put.
            if i >= 3 and action["action"] == "put":
                change = parse_action(prev[1])
                outputs = {"slice": SLICE_OUTPUT_TYPES, "break": BREAK_OUTPUT_TYPES}
                item = change["object"]
                if (
                    _norm(item) in outputs.get(change["action"], {})
                    and steps[i - 2][1] == "find " + action["receptacle"]
                    and steps[i - 3][1] == "pick " + item
                ):
                    steps[i - 1 : i + 1] = current, prev
        self._align_transfers(steps)
        return steps

    def _align_transfers(self, steps):
        # Opening a destination with a free hand also fixes the instance before pickup.
        for i in range(2, len(steps) - 1):
            find, opening, put = steps[i - 1 : i + 2]
            if opening[0] != "action" or not opening[1].startswith("open "):
                continue
            target = opening[1][5:]
            if (
                find[1] == "find " + target
                and put[1] == "put " + target
                and re.match(
                    r"\s*(?:please\s+)?open\s+(?:(?:a|an|the)\s+)?" + re.escape(target) + r"\b",
                    self._instruction,
                    re.I,
                )
                and all(k == "action" and v.startswith(("find ", "pick ")) for k, v, _ in steps[: i - 1])
            ):
                del steps[i]
                steps[:0] = [find, opening]
                break

        near = re.search(r"\b(?:near|beside|next to)\s+(?:(?:the|a|an)\s+)?([\w ]+)", self._instruction, re.I)
        if not near:
            return
        objects = self.env.last_event.metadata["objects"]
        anchors = [o for o in objects if _norm(o["objectType"]) == _norm(near[1])]
        if len(anchors) != 1:
            return
        anchor = anchors[0]
        for i in range(len(steps) - 1, 0, -1):
            kind, cmd, _ = steps[i]
            if kind != "action" or not cmd.startswith("put ") or steps[i - 1][1] != "find " + cmd[4:]:
                continue
            sites = [o for o in objects if _norm(o["objectType"]) == _norm(cmd[4:])]
            if len(sites) == 1 and sites[0]["objectId"] in (anchor.get("parentReceptacles") or []):
                locate = ("action", "find " + anchor["objectType"], None)
                if i < 2 or steps[i - 2] != locate:
                    steps.insert(i - 1, locate)

    @staticmethod
    def _placement_names(steps, objects):
        """Unify mixed names for a fixture and its unique receiving surface."""
        names = {cmd[4:] for kind, cmd, _ in steps if kind == "action" and cmd.startswith("put ")}
        if len(names) < 2:
            return {}
        by_type = {name: [o for o in objects if o.get("objectType") == name] for name in names}
        aliases = {}
        for name, matches in by_type.items():
            if len(matches) != 1 or matches[0].get("receptacle") is not False:
                continue
            prefix = matches[0]["objectId"] + "|"
            receivers = [
                o for o in objects if o.get("receptacle") and o.get("objectId", "").startswith(prefix)
            ]
            if len(receivers) == 1:
                surface = receivers[0]["objectType"]
                if len(by_type.get(surface, [])) == 1:
                    aliases[name] = surface
        return aliases

    @staticmethod
    def _placement_steps(steps, aliases):
        resolved = list(steps)
        for i, (kind, command, _) in enumerate(steps):
            if kind != "action" or not command.startswith("put ") or command[4:] not in aliases:
                continue
            name = command[4:]
            resolved[i] = ("action", "put " + aliases[name], None)
            if i and steps[i - 1] == ("action", "find " + name, None):
                resolved[i - 1] = ("action", "find " + aliases[name], None)
        return resolved

    def _floor_source(self, name):
        objects = self.env.last_event.metadata["objects"]
        items = [o for o in objects if o["objectType"] == name]
        if len(items) != 1 or not items[0].get("pickupable") or items[0].get("isMoving") is not False:
            return None
        floors = [o for o in objects if o["objectType"] == "Floor"]
        if (
            len(floors) == 1
            and floors[0].get("receptacle")
            and items[0].get("parentReceptacles") == [floors[0]["objectId"]]
        ):
            return items[0].get("axisAlignedBoundingBox")

    def _release_sites(self, steps):
        """Resolve the item and the last approach for unconditional free releases."""
        held = focus = None
        releases = []
        for pos, (kind, command, _) in enumerate(steps):
            if kind != "action":
                return []
            event = parse_action(command)
            op = event["action"]
            if op == "pick":
                held = event["object"]
            elif op == "find":
                focus = event["object"]
            elif op == "drop":
                if not held or not focus or pos == 0:
                    return []
                if steps[pos - 1][1] == "find " + focus:
                    releases.append((pos, held, focus))
                elif (
                    pos >= 2
                    and steps[pos - 2][1] == "find " + held
                    and steps[pos - 1][1] == "pick " + held
                    and self._floor_source(held)
                    and all(cmd != "pick " + held for _, cmd, _ in steps[: pos - 2])
                ):
                    releases.append((pos, held, "Floor"))
                else:
                    return []
                held = None
            elif op in ("put", "throw") or (op == "break" and event["object"] == held):
                held = None
        return releases

    def _landing_feedback(self, steps):
        if sum(command == "drop" for _, command, _ in steps) < 2:
            return ""
        previous = {}
        for pos, item, site in self._release_sites(steps):
            if site in previous:
                start, first = previous[site]
                supports = [o for o in self.env.last_event.metadata["objects"] if o["objectType"] == site]
                if (
                    first != item
                    and len(supports) == 1
                    and supports[0].get("receptacle")
                    and not supports[0].get("pickupable")
                    and not any(cmd == "pick " + first for _, cmd, _ in steps[start + 1 : pos])
                ):
                    # A common floor need not imply a common release point.
                    if site == "Floor":
                        a, b = self._floor_source(first), self._floor_source(item)
                        if (
                            a
                            and b
                            and any(
                                abs(a["center"][k] - b["center"][k]) > a["size"][k] + b["size"][k]
                                for k in ("x", "z")
                            )
                        ):
                            if steps[start - 1][1] == "pick " + first and steps[pos - 1][1] == "pick " + item:
                                return ""
                            return (
                                f"{first} and {item} already rest in separate places on {site}. "
                                "Returning to the center would use the same landing point twice. "
                                "Each item can be lifted and released at its own location. For each one, "
                                "use find(item), pick(item), drop() in succession. The first call approaches "
                                f"the item low over {site}. Keep both releases and the rest of the task."
                            )
                    return (
                        f"The approaches to {site} release {first} and {item} at the same point. "
                        "The second impact can displace the first item. Preserve the original drop() calls. "
                        f"After each drop(), retrieve the loose item with find and pick, approach {site} "
                        "and use put to select a separate resting position on that support."
                    )
            previous[site] = pos, item
        return ""

    def _program_feedback(self, steps):
        """Check native operations and the single hand before committing a program."""
        commands = [value for kind, value, _ in steps if kind == "action"]
        scene = self.env.last_event.metadata
        feedback = self._operation_feedback(steps, commands, scene)
        # Branches can change the hand. Only combine unconditional errors
        # in the single revision the planner already has.
        if any(
            recovery and parse_action(recovery)["action"] in ("pick", "put", "drop", "throw", "break")
            for _, _, recovery in steps
        ):
            return feedback
        held = next((o.get("objectType") for o in scene.get("inventoryObjects", [])), None)
        try:
            validate_repair_inventory(commands, {"is_holding": held, "available_object_types": self.objs})
        except ValueError as exc:
            return f"{feedback} {exc}".strip()
        return feedback

    def _operation_feedback(self, steps, commands, scene):
        transformed = {}
        hand = None
        powered = {e["object"] for e in map(parse_action, commands) if e["action"] == "turn_on"}
        heating_sites = {
            ident.split("|")[0]
            for o in scene["objects"]
            if o["objectType"] in powered
            for ident in o.get("controlledObjects") or []
        }
        placements = {}
        focus = previous_focus = None
        for pos, command in enumerate(commands):
            event = parse_action(command)
            name = event.get("object")
            if event["action"] == "find":
                previous_focus, focus = focus, name
            elif event["action"] == "pour" and previous_focus and focus:
                controls = {
                    i.split("|")[0]
                    for o in scene["objects"]
                    if o["objectType"] == focus
                    for i in o.get("controlledObjects") or []
                }
                if controls == {previous_focus} and focus in powered:
                    return (
                        f"The last find directs the pour at {focus}, the control for {previous_focus}. "
                        f"Approach {previous_focus} with the filled vessel immediately before pouring."
                    )
            elif event["action"] not in ("turn_on", "turn_off"):
                previous_focus = None
            if event["action"] == "pick" and name in transformed:
                return (
                    f"{command} selects the original type after slicing its only instance. "
                    f"The pieces can be found and picked as {transformed[name]}."
                )
            if event["action"] == "pick":
                hand = name
                # A vessel already at its requested station can be repositioned
                # empty. A pickup after loading may separate it from its cargo.
                if (
                    name in placements.values()
                    and name not in placements
                    and heating_sites
                    and len(commands) == len(steps)
                ):
                    delivery = next((s for s in commands[pos + 1 : pos + 3] if not s.startswith("find ")), "")
                    site = delivery[4:] if delivery.startswith("put ") else None
                    vessels = [o for o in scene["objects"] if o["objectType"] == name]
                    if site in heating_sites and len(vessels) == 1 and vessels[0].get("receptacle"):
                        supports = [
                            i for i in vessels[0].get("parentReceptacles") or [] if i.split("|")[0] == site
                        ]
                        if len(supports) == 1 and any(
                            supports[0] in (o.get("controlledObjects") or [])
                            and "turn_on " + o["objectType"] in commands[pos + 1 :]
                            for o in scene["objects"]
                        ):
                            return (
                                f"{name} starts on {site}. Lifting it with loose contents can leave them behind. "
                                f"Perform the requested pick and put of {name} on {site} before loading it there."
                            )
                placements.pop(name, None)
            elif event["action"] == "open" and name and name == hand:
                return (
                    f"The program opens {name} while carrying it. Its footprint can change before "
                    "placement. Perform the opening on its support and secure moving parts for "
                    "transport. Preserve any final state specified in the instruction."
                )
            elif event["action"] in RELEASE_ACTIONS:
                site = event.get("receptacle")
                if (
                    site
                    and hand
                    and site == hand
                    and sum(o["objectType"] == hand for o in scene["objects"]) == 1
                ):
                    return (
                        f"{hand} is the item in the gripper. Select a separate supporting surface "
                        f"as the destination for {command}."
                    )
                product = SLICE_OUTPUT_TYPES.get((hand or "").casefold())
                # A fixed appliance receives the prepared load. The intact
                # ingredient may lack the capability of its cooked form.
                if (
                    site in powered
                    and product
                    and "cookable" in self.product_capabilities.get(product, ())
                    and any(o["objectType"] == hand and o.get("cookable") is False for o in scene["objects"])
                    and any(
                        o["objectType"] == site
                        and o.get("toggleable")
                        and o.get("receptacle")
                        and not o.get("pickupable")
                        for o in scene["objects"]
                    )
                ):
                    return (
                        f"{hand} becomes cookable as {product}. Prepare it on a work surface "
                        f"or in a suitable vessel before loading {site}."
                    )
                if site and hand:
                    raw = next((n for n, out in transformed.items() if out == hand), None)
                    if (
                        placements.get(site) in heating_sites
                        and raw
                        and placements.get(raw) != site
                        and any(
                            o["objectType"] == site and (o.get("receptacle") or o.get("canFillWithLiquid"))
                            for o in scene["objects"]
                        )
                        and any(
                            o["objectType"] == raw
                            and o.get("breakable")
                            and all(p.split("|")[0] != site for p in o.get("parentReceptacles") or [])
                            for o in scene["objects"]
                        )
                    ):
                        vessels = {
                            o["objectType"]
                            for o in scene["objects"]
                            if o.get("receptacle")
                            and o.get("canFillWithLiquid")
                            and o.get("pickupable")
                            and o["objectType"] in ("Pot", "Pan")
                        }
                        named = set(re.findall(r"[a-z]+", self._instruction.casefold()))
                        receiver = (
                            next(iter(vessels))
                            if site.casefold() not in named and site not in vessels and len(vessels) == 1
                            else site
                        )
                        prepare = "break" if raw.casefold() in BREAK_OUTPUT_TYPES else "slice"
                        return (
                            f"{prepare}('{raw}') creates {hand} where {raw} rests. To catch it in {receiver}, "
                            f"position {receiver} on the burner, then pick('{raw}'), find('{receiver}'), "
                            f"put('{receiver}'), find('{raw}') and {prepare}('{raw}') "
                            f"there. The {hand} is already inside. Activating the burner heats the "
                            "contents and cooks cookable items in place. A second cook call on a "
                            "cooked item fails."
                        )
                    placements[hand] = site
                hand = None
            feature = CAPABILITIES.get(event["action"])
            product = name or event.get("receptacle")
            supported = self.product_capabilities.get(product)
            if feature and supported is not None and feature not in supported:
                vessel = placements.get(product)
                if event["action"] == "cook" and vessel and placements.get(vessel) in heating_sites:
                    return (
                        f"{product} lacks cookable. The program already loads it into {vessel} "
                        f"on {placements[vessel]}. Keep the preparation, transfers and switch operations "
                        f"for contact heating. Omit the unsupported call cook('{product}')."
                    )
                return (
                    f"{command} needs {feature}. After preparation {product} supports "
                    f"{', '.join(supported)}. Use a supported operation for this step."
                )
            candidates = [o for o in scene["objects"] if o["objectType"] == name]
            if event["action"] in ("slice", "break") and len(candidates) == 1:
                products = SLICE_OUTPUT_TYPES if event["action"] == "slice" else BREAK_OUTPUT_TYPES
                if name.casefold() in products:
                    transformed[name] = products[name.casefold()]
            if feature and candidates and all(o.get(feature) is False for o in candidates):
                message = f"{command} needs {feature}, which {name} lacks in this scene."
                if event["action"] == "cook" and placements.get(name) in powered:
                    site = placements[name]
                    output = SLICE_OUTPUT_TYPES.get(name.casefold())
                    forms = self.product_capabilities
                    if (
                        output in forms
                        and "cookable" not in forms[output]
                        and any(
                            o["objectType"] == site
                            and o.get("isHeatSource")
                            and o.get("receptacle")
                            and o.get("toggleable")
                            for o in scene["objects"]
                        )
                    ):
                        return (
                            f"{name} and {output} lack the cookable capability for CookObject. "
                            f"Loading {name} into {site} and operating its switch supplies heat. "
                            "Keep that heating cycle and remove the separate cook call."
                        )
                if event["action"] == "clean" and "Faucet" in powered:
                    message += (
                        f" Keep {name} as the subject of the requested wash. "
                        f"The faucet rinses {name} during the turn_on and turn_off cycle. "
                        f"Remove clean('{name}') and complete the rinse before the next transfer."
                    )
                return message
        if (
            any(c.startswith("emptyLiquid ") for c in commands)
            and "pour" not in commands
            and not any(recovery == "pour" for _, _, recovery in steps)
            and re.search(r"\bpour(?:ing)?\b[^,.;]*\b(?:into|onto|in|on)\b", self._instruction, re.I)
        ):
            return (
                "The instruction requests a pour. emptyLiquid discards liquid without a destination. "
                "Use the destination phrase in the instruction to identify the receiving surface. "
                "Pick up the container, fill it, find that surface and use pour(). "
                "The container remains in hand."
            )
        # A matching initial position can hide a requested transfer in a
        # sequence of navigation calls. Check the actual vessel and its control.
        if heating_sites and len(commands) == len(steps):
            request = self._instruction
            for vessel in sorted(set(placements.values()) - set(placements)):
                if "pick " + vessel in commands:
                    continue
                items = [o for o in scene["objects"] if o["objectType"] == vessel]
                if (
                    len(items) != 1
                    or not items[0].get("pickupable")
                    or not items[0].get("receptacle")
                    or items[0].get("receptacleObjectIds")
                    or items[0].get("isFilledWithLiquid")
                ):
                    continue
                for support in items[0].get("parentReceptacles") or []:
                    site = support.split("|")[0]
                    if site not in heating_sites or not any(
                        o["objectType"] in powered and support in (o.get("controlledObjects") or [])
                        for o in scene["objects"]
                    ):
                        continue
                    placement = (
                        rf"\b(?:put|place|move|set)\s+(?:(?:the|a|an)\s+)?{re.escape(vessel)}"
                        rf"\s+(?:on|onto|to)\s+(?:(?:the|a|an)\s+)?{re.escape(site)}\b"
                    )
                    if re.search(placement, request, re.I):
                        return (
                            f"The instruction asks for a placement of {vessel} on {site}. "
                            "The program locates the two objects and omits the transfer. "
                            f"Position the empty {vessel} on {site} with pick and put before loading it."
                        )
        return ""

    def _missing_load(self, command):
        """Check whether the failed delivery left this appliance without its load."""
        records = self.wrapper.records
        failed = {}
        for step in reversed(records):
            result = step.get("execution", {})
            if result.get("success") and step["action"].startswith(("turn_on ", "turn_off ")):
                break
            if result.get("native_failure", {}).get("action") == "PutObject":
                target = step["observation"].get("target") or {}
                if target.get("id"):
                    failed[target["id"]] = step["action"]
        if not failed:
            return
        name = parse_action(command)["object"]
        resolver = self.wrapper.stm.resolver
        control = resolver(name)[1]
        if not control or not control.get("toggleable") or control.get("isToggled") is not False:
            return
        # A preliminary placement or fill can still supply the missing load.
        if any(
            p.type == "required-before"
            and p.matches_trigger(parse_action(command))
            and p.response["action"] in ("put", "fillLiquid", "pour")
            for p in self.wrapper.temporal_predicates
        ):
            return
        sites = control.get("controlledObjects") or [control["objectId"]]
        if len(sites) != 1:
            return
        objects = self.env.last_event.metadata["objects"]
        site = next((o for o in objects if o["objectId"] == sites[0]), None)
        if not site:
            return
        # Overlapping bounds can make THOR list the fixed support and
        # appliance as each other's contents. A supporting surface is not cargo.
        supports = set(site.get("parentReceptacles") or [])
        fixed = {
            o["objectId"]
            for o in objects
            if o["objectId"] in supports
            and o.get("receptacle")
            and o.get("pickupable") is False
            and o.get("moveable") is False
        }
        contents = site.get("receptacleObjectIds")
        if contents and fixed:
            contents = [ident for ident in contents if ident not in fixed]
        if contents and len(contents) == 1 and contents[0] in failed:
            # A vessel may have reached the device after its own loading failed.
            site = next(
                (
                    o
                    for o in objects
                    if o["objectId"] == contents[0]
                    and o.get("pickupable")
                    and sites[0] in (o.get("parentReceptacles") or [])
                ),
                None,
            )
            contents = site.get("receptacleObjectIds") if site else None
            fixed = set()
        if (
            site
            and site["objectId"] in failed
            and contents == []
            and not site.get("isFilledWithLiquid")
            and not any(
                site["objectId"] in (o.get("parentReceptacles") or [])
                for o in objects
                if o["objectId"] not in fixed
            )
        ):
            return dict(
                failed=failed[site["objectId"]], empty_receiver=site["objectId"], control=control["objectId"]
            )

    def _return_unplaced(self, pending, remaining=()):
        """Return an undelivered item when the program moves on without it."""
        records = self.wrapper.records
        if not pending or not records:
            return
        failed = records[-1].get("observation", {}).get("target") or {}
        next_use = 1 if failed.get("type") and pending[0] == "find " + failed["type"] else 0
        fill_site = None
        for offset, call in enumerate(pending):
            if not call:
                if offset < len(remaining):
                    kind, check, fallback = remaining[offset]
                    if kind == "assert" and check[1:] == ["is", "open"] and fallback == "open " + check[0]:
                        continue
                return
            event = parse_action(call)
            action = event["action"]
            if action == "fillLiquid" and offset == next_use:
                # An unsuccessful transfer leaves the solid in the gripper.
                # A fill of that vessel does not consume the solid. Look ahead
                # for a release or branch that could still use the gripper.
                if (
                    failed.get("type") == event["object"]
                    and failed.get("canFillWithLiquid")
                    and failed.get("contents") == []
                ):
                    fill_site = failed.get("id")
            if action == "turn_on" and offset == 0:
                if failed.get("type") == event["object"] and failed.get("contents"):
                    break
            if action in ("pick", "put", "drop", "throw", "pour", "break"):
                if action != "pick":
                    return
                break
        else:
            if not fill_site:
                return
        scene = self.env.last_event.metadata
        if fill_site:
            receivers = [o for o in scene["objects"] if o["objectType"] == failed["type"]]
            if (
                len(receivers) != 1
                or receivers[0]["objectId"] != fill_site
                or receivers[0].get("receptacleObjectIds") != []
            ):
                return
        inventory = scene.get("inventoryObjects", [])
        if len(inventory) != 1:
            return
        ident = inventory[0]["objectId"]
        pickup = next(
            (
                r
                for r in reversed(records)
                if r.get("execution", {}).get("success") and parse_action(r["action"])["action"] == "pick"
            ),
            None,
        )
        original = (pickup["observation"].get("target") or {}) if pickup else {}
        parents = original.get("parents") or []
        if original.get("id") != ident or len(parents) > 1:
            return
        objects = {o["objectId"]: o for o in scene["objects"]}
        if parents:
            site = parents[0]
        else:
            # Some movable objects start without a registered support. Try one
            # fixed work surface through the same guarded find and put calls.
            workspace = min(
                (
                    o
                    for o in objects.values()
                    if o["objectType"] in ("CounterTop", "DiningTable")
                    and o.get("receptacle")
                    and not o.get("pickupable")
                    and o["objectId"] != failed.get("id")
                ),
                key=lambda o: o.get("distance", float("inf")),
                default=None,
            )
            if not workspace:
                return
            site = workspace["objectId"]
        source, item = objects.get(site, {}), objects.get(ident, {})
        if not source.get("receptacle") or source.get("pickupable"):
            return
        # The gripper may have opened the item on its support before picking it
        # up. Recover the previous opening state for this exact instance.
        was_closed = original.get("isOpen") is False
        if original.get("isOpen") and failed.get("id") == site:
            for record in reversed(records):
                target = record.get("observation", {}).get("target") or {}
                if (
                    target.get("id") == ident
                    and record.get("execution", {}).get("success")
                    and record["action"].startswith(("open ", "close "))
                ):
                    was_closed = (
                        record["action"].startswith("open ")
                        and target.get("isOpen") is False
                        and target.get("parents") == [site]
                    )
                    break
        close = item.get("openable") and item.get("isOpen") and was_closed
        if not close and failed.get("id") == site:
            return
        name = source["objectType"]
        commands = [("find " + name, site), ("put " + name, site)]
        if close:
            commands.insert(0, ("close " + item["objectType"], ident))
        # Returning to the pickup site changes the viewpoint. A previously
        # adjacent pickup may now refer to an object across the room.
        upcoming = parse_action(pending[0]) if pending[0] else {}
        resume = (
            ["find " + upcoming["object"]]
            if upcoming.get("action") in ("pick", "turn_on", "fillLiquid")
            else []
        )
        self.wrapper._trace(
            dict(
                stage="program_return",
                item=ident,
                source=site,
                alternate=not parents,
                actions=[cmd for cmd, _ in commands],
                resume=resume,
            )
        )
        for pos, (cmd, target) in enumerate(commands):
            current = self.env.last_event.metadata.get("inventoryObjects", [])
            if not current or current[0]["objectId"] != ident:
                return
            with self.executor.object_instance(target):
                self.wrapper.preview([a for a, _ in commands[pos:]] + resume + pending)
                result = self.wrapper.interact(cmd)
            self.step_results.append(result)
            if not result.get("success"):
                return
        if resume:
            self.wrapper.preview(resume + pending)
            self.step_results.append(self.wrapper.interact(resume[0]))

    def _restore_cleared_site(self):
        """Reinstate a planned placement temporarily cleared for a release."""
        steps = [r for r in self.wrapper.records if r.get("execution", {}).get("success")]
        if not steps or steps[-1]["action"] != "drop" or steps[-1].get("remedial"):
            return
        scene = self.env.last_event.metadata
        obs = steps[-1]["observation"]
        site = (obs.get("target") or {}).get("id")
        released = (obs.get("held") or {}).get("id")
        objects = {o["objectId"]: o for o in scene["objects"]}
        support = objects.get(site, {})
        if (
            not released
            or objects.get(released, {}).get("isBroken")
            or scene.get("inventoryObjects")
            or not support.get("receptacle")
            or support.get("pickupable")
            or support.get("openable")
            or support.get("isToggled")
            or support.get("isFilledWithLiquid")
            or support.get("temperature") == "Hot"
        ):
            return
        # Track placements by instance. A later move in the original program
        # supersedes its earlier goal, regardless of intervening actions.
        goals, cleared = set(), {}
        for step in steps[:-1]:
            view = step["observation"]
            target = view.get("target") or {}
            cargo = (view.get("held") or {}).get("id")
            if step["action"].startswith("pick "):
                ident = target.get("id")
                cleared.pop(ident, None)
                if step.get("remedial") and ident in goals and site in (target.get("parents") or []):
                    cleared[ident] = None
                goals.discard(ident)
            elif step["action"].startswith("put ") and cargo:
                if not step.get("remedial") and target.get("id") == site:
                    goals.add(cargo)
                elif step.get("remedial") and cargo in cleared:
                    cleared[cargo] = target.get("id")
        if len(cleared) != 1:
            return
        ident, temp = cleared.popitem()
        item = objects.get(ident, {})
        if (
            not item.get("pickupable")
            or not temp
            or temp == site
            or ident == released
            or temp not in (item.get("parentReceptacles") or [])
        ):
            return
        name, destination = item["objectType"], support["objectType"]
        actions = ["find " + name, "pick " + name, "find " + destination, "put " + destination]
        self.wrapper._trace(
            dict(
                stage="program_restore",
                item=ident,
                source=temp,
                destination=site,
                released=released,
                actions=actions,
            )
        )
        for j, target in enumerate((ident, ident, site, site)):
            if j == 1:
                # The landing reported on release may still be changing. Recheck
                # after moving away, before picking anything up for the return.
                state = self.env.settle_for_planning(max_passes=40)
                self.wrapper._trace(dict(stage="program_landing", released=released, **state))
                objects = {o["objectId"]: o for o in self.env.last_event.metadata["objects"]}
                landed = objects.get(released, {})
                parents = landed.get("parentReceptacles") or []
                if (
                    not state["settled"]
                    or not parents
                    or landed.get("isBroken")
                    or landed.get("isMoving")
                    or landed.get("isToggled")
                    or landed.get("temperature") == "Hot"
                    or temp not in (objects.get(ident, {}).get("parentReceptacles") or [])
                ):
                    return
                contents = objects.get(site, {}).get("receptacleObjectIds") or []
                if site in parents or released in contents:
                    # A stationary load may leave a free strip for the return.
                    # Require agreement in both directions before attempting it.
                    if parents != [site] or released not in contents:
                        return
                    span = placement_span(
                        dict(held=dict(id=ident), target=dict(id=site, contents=contents)), objects.values()
                    )
                    if not span or span["outer_gap"] <= span["held"]:
                        return
            inventory = self.env.last_event.metadata.get("inventoryObjects", [])
            if [o["objectId"] for o in inventory] != ([ident] if j >= 2 else []):
                return
            with self.executor.object_instance(target):
                self.wrapper.preview(actions[j:])
                result = self.wrapper.interact(actions[j])
            self.step_results.append(result)
            if not result.get("success"):
                return

    def _approach_for_transfer(self, command):
        """Resolve the next interaction from successful movements, including corrections."""
        event = parse_action(command)
        op = event["action"]
        if op not in ("put", "dirty", "clean", "slice", "fillLiquid", "emptyLiquid", "break"):
            return
        records = self.wrapper.records
        recent = [s for s in records if s.get("execution", {}).get("success")]
        if not recent:
            return
        if op == "put":
            if not self.env.last_event.metadata.get("inventoryObjects"):
                return
            target = event["receptacle"]
            focus = next(
                (
                    parse_action(s["action"])["object"]
                    for s in reversed(recent)
                    if s["action"].startswith("find ")
                ),
                None,
            )
            if focus and focus != target:
                return "find " + target
        elif recent[-1]["action"].startswith("put "):
            placed = recent[-1]["observation"].get("held") or {}
            target = event["object"]
            if placed.get("type") == target:
                return "find " + target

    def _cooked_after_activation(self, food, activation):
        """Read a closed appliance's load without changing the gripper's bindings."""
        records = self.wrapper.records
        if records and records[-1].get("action") == activation:
            target = records[-1]["observation"].get("target") or {}
            if target.get("openable") and target.get("isOpen") is False and target.get("id"):
                objects = self.env.last_event.metadata["objects"]
                matches = [
                    o
                    for o in objects
                    if o["objectType"].casefold() == food.casefold() and not o.get("isSliced")
                ]
                if len(matches) != 1:
                    return False
                item = matches[0]
                return (
                    target["id"] in (item.get("parentReceptacles") or [])
                    and item.get("cookable") is True
                    and item.get("isCooked") is True
                )
        return self.check_assert("is", food, "cooked")

    def _already_picked(self, command, pending):
        """A successful correction can perform a later pickup in the same program."""
        name = parse_action(command)["object"]
        if command.startswith("find ") and (not pending or pending[0] != "pick " + name):
            return False
        records = self.wrapper.records
        if not records:
            return False
        inventory = self.env.last_event.metadata.get("inventoryObjects") or []
        if len(inventory) != 1:
            return False
        last = next(
            (
                r
                for r in reversed(records)
                if r.get("execution", {}).get("success")
                and r["action"].startswith(("pick ", "put ", "drop", "throw", "break "))
            ),
            None,
        )
        if not last or not last.get("remedial") or not last["action"].startswith("pick "):
            return False
        ident = (last["observation"].get("target") or {}).get("id")
        if not ident or inventory[0]["objectId"] != ident or not self.check_assert("in", name, "hands"):
            return False
        self.wrapper._trace(
            dict(stage="program_already_held", pending=command, target_id=ident, after=last["action"])
        )
        return True

    def _already_switched_off(self, command):
        records = self.wrapper.records
        name = parse_action(command)["object"]
        resolver = self.wrapper.stm.resolver
        ident, target = resolver(name)
        if not ident or not target or not target.get("toggleable") or target.get("isToggled") is not False:
            return False
        for step in reversed(records):
            if (
                step.get("action", "").startswith(("turn_on ", "turn_off "))
                and step.get("execution", {}).get("success")
                and (step["observation"].get("target") or {}).get("id") == ident
            ):
                if step.get("remedial") and step["action"] == command:
                    self.wrapper._trace(
                        dict(stage="program_already_off", pending=command, target_id=ident, isToggled=False)
                    )
                    return True
                break
        return False

    def _plan_steps(self, instruction):
        self.generated_plan = self.plan(instruction)
        releases = []
        try:
            steps = self._prepare_steps(self.generated_plan)
        except ValueError as exc:
            feedback = f"Program syntax error. {exc}"
        else:
            if self.wrapper is None:
                return steps
            feedback = self._program_feedback(steps)
            if not feedback:
                feedback = self._landing_feedback(steps)
                if feedback:
                    releases = [(obj, site) for _, obj, site in self._release_sites(steps)]
        if not feedback:
            return steps
        if self.wrapper is not None:
            self.wrapper._trace(
                {"stage": "program_feedback", "proposal": self.generated_plan, "error": feedback}
            )
        revision = self.plan(instruction, feedback=feedback)
        revised = self._prepare_steps(revision)
        if self.wrapper is not None:
            remaining = self._program_feedback(revised)
            if releases and (
                remaining or releases != [(obj, site) for _, obj, site in self._release_sites(revised)]
            ):
                self.wrapper._trace(
                    {
                        "stage": "program_warning",
                        "proposal": revision,
                        "error": remaining or "Revision changed the requested releases.",
                    }
                )
                return steps
            if remaining:
                self.wrapper._trace({"stage": "program_warning", "error": remaining})
        self.generated_plan = revision
        return revised

    def _commands(self, steps):
        planner = self.executor
        liquids = set(re.findall(r"\b(water|coffee|wine)\b", self._instruction.lower()))
        focus = filled = load = None
        for pos, (kind, value, recovery) in enumerate(steps):
            if kind == "assert":
                item, relation, state = value
                if self.check_assert(relation, item, state) or recovery is None:
                    continue
                value = recovery
                if self.wrapper is not None:
                    self.plan_steps[pos] = {"action": value}
            pending = [v if k == "action" else None for k, v, _ in steps[pos + 1 :]]
            event = parse_action(value)
            op = event["action"]
            name = event["object"] or event["receptacle"]
            held = self.env.last_event.metadata["inventoryObjects"]
            if self.wrapper is None and load and op in ("find", "turn_on"):
                planner.bind_load_control(name, *load)

            if op in ("pick", "put", "fillLiquid") and self.wrapper is None:
                for access in planner.access(name, op):
                    yield None, access, [value] + pending

            if op == "pick" and any(cmd and cmd.startswith("put ") for cmd in pending):
                _, obj = planner.get_obj_id_from_name(*planner.object_reference(name))
                if obj and obj["pickupable"] and obj["openable"] and obj["isOpen"]:
                    requested = re.search(
                        r"\b(?:open|close)\s+(?:(?:a|an|the)\s+)?" + re.escape(name) + r"\b",
                        self._instruction,
                        re.I,
                    )
                    close_after_pick = self.wrapper is not None and any(
                        p.type == "immediate-after"
                        and p.response["action"] == "close"
                        and _norm(p.response.get("object")) == _norm(name)
                        and p.matches_trigger(event)
                        for p in self.wrapper.temporal_predicates
                    )
                    if not requested and not close_after_pick:
                        yield None, "close " + name, [value] + pending
            elif op == "fillLiquid":
                _, obj = planner.get_obj_id_from_name(*planner.object_reference(name))
                if (
                    obj
                    and obj["isFilledWithLiquid"]
                    and obj.get("fillLiquid") != event["liquid"]
                    and event["liquid"] in liquids
                ):
                    yield None, "emptyLiquid " + name, [value] + pending
            elif op == "turn_on":
                _, obj = planner.get_obj_id_from_name(*planner.object_reference(name))
                if obj and obj["receptacle"] and obj["toggleable"] and obj["openable"] and obj["isOpen"]:
                    yield None, "close " + name, [value] + pending
            elif (
                op == "put"
                and held
                and _norm(name) == _norm(held[0]["objectType"])
                and focus
                and _norm(focus) != _norm(name)
            ):
                _, obj = planner.get_obj_id_from_name(*planner.object_reference(focus))
                if obj and obj["receptacle"]:
                    value = "put " + focus
            elif op == "pour":
                if not held and filled:
                    vessel = planner.get_obj(filled)
                    if vessel["isFilledWithLiquid"] and vessel["pickupable"]:
                        with planner.object_instance(filled) as source:
                            yield None, "find " + source, ["pick " + source, value] + pending
                            yield None, "pick " + source, [value] + pending
                        if focus and focus != source:
                            yield None, "find " + focus, [value] + pending
                        held = self.env.last_event.metadata["inventoryObjects"]
                if held and len(liquids) == 1:
                    obj = planner.get_obj(held[0]["objectId"])
                    liquid = next(iter(liquids))
                    if obj["canFillWithLiquid"] and not already_filled(obj, liquid):
                        refill = f"fillLiquid {obj['objectType']} {liquid}"
                        if obj["isFilledWithLiquid"]:
                            yield None, "emptyLiquid " + obj["objectType"], [refill, value] + pending
                        yield None, refill, [value] + pending
                filled = None

            before = len(self.step_results)
            yield pos, value, pending
            if len(self.step_results) == before or not self.step_results[-1]["success"]:
                continue
            if op == "find":
                focus = parse_action(self.step_results[-1]["action"])["object"]
            elif op == "pour" and focus and len(liquids) == 1 and pos and steps[pos - 1][1] == "find " + focus:
                # RotateHeldObject confirms discharge at the source only.
                liquid = next(iter(liquids))
                fill = rf"\bfill\s+(?:(?:a|an|the)\s+)?{re.escape(focus)}\s+with\s+{liquid}\b"
                if re.search(fill, self._instruction, re.I) and not re.search(r"\bfrom\b", self._instruction, re.I):
                    _, receiver = planner.get_obj_id_from_name(*planner.object_reference(focus))
                    if (
                        receiver
                        and receiver["canFillWithLiquid"]
                        and not receiver["isFilledWithLiquid"]
                        and not receiver["isPickedUp"]
                    ):
                        yield None, f"fillLiquid {focus} {liquid}", pending
            elif op == "fillLiquid":
                filled, _ = planner.get_obj_id_from_name(*planner.object_reference(name))
            elif self.wrapper is None and op == "put" and held:
                item_id = held[0]["objectId"]
                supports = planner.get_obj(item_id)["parentReceptacles"] or []
                if len(supports) > 1:
                    targets = planner.get_receptacle_targets(*planner.object_reference(value[4:]))
                    supports = [o["objectId"] for o in targets if o["objectId"] in supports]
                load = (supports[0], item_id) if len(supports) == 1 else None

    def run(self, instruction: str, *, program=None):
        self.step_results = []
        self.plan_steps = []
        self._instruction = strip_requirement(instruction)
        if program is None:
            steps = self._plan_steps(self._instruction)
        else:
            self.generated_plan = program
            steps = self._prepare_steps(program)
        if self.wrapper is None:
            for _, command, _ in self._commands(steps):
                self.step_results.append(self.executor.interact(command, planned=True))
            return self.step_results

        aliases = self._placement_names(steps, self.env.last_event.metadata["objects"])
        if aliases:
            self.wrapper._trace(dict(stage="program_placement_names", aliases=aliases))
            steps = self._placement_steps(steps, aliases)
        # Keep program positions stable across conditional branches and helper actions.
        self.plan_steps = [{"action": v} if k == "action" else None for k, v, _ in steps]
        actions = [step["action"] for step in self.plan_steps if step]
        self.wrapper.infer_temporal_rules(self._instruction, program=actions)
        for pos, value, pending in self._commands(steps):
            if (
                value.startswith("find ")
                and pending
                and (pending[0] or "").startswith("put ")
                and self.env.last_event.metadata.get("inventoryObjects")
            ):
                item = parse_action(value)["object"]
                site = parse_action(pending[0])["receptacle"]
                if item != site and self.check_assert("in", item, "hands"):
                    self.wrapper._trace(
                        dict(
                            stage="program_approach",
                            original=value,
                            action="find " + site,
                            pending=pending[0],
                        )
                    )
                    value = "find " + site
            if value.startswith(("pick ", "find ")) and self._already_picked(value, pending):
                continue
            if value.startswith("turn_off ") and self._already_switched_off(value):
                continue
            # A powered appliance can cook its load during ToggleObjectOn.
            # Treat the direct call inside this cycle as a conditional fallback.
            if value.startswith("cook ") and pending and self.step_results:
                previous = self.step_results[-1]
                on = previous.get("action", "")
                food = parse_action(value)["object"]
                if (
                    previous.get("success")
                    and on.startswith("turn_on ")
                    and pending[0] == "turn_off " + on.split(" ", 1)[1]
                    and self._cooked_after_activation(food, on)
                ):
                    self.wrapper._trace(
                        dict(
                            stage="program_satisfied",
                            pending=value,
                            after=on,
                            observed=dict(cookable=True, isCooked=True),
                        )
                    )
                    continue
            approach = self._approach_for_transfer(value)
            if approach:
                self.wrapper._trace(dict(stage="program_approach", action=approach, pending=value))
                self.wrapper.preview([approach, value] + pending)
                move = self.wrapper.interact(approach)
                self.step_results.append(move)
                if not move.get("success"):
                    self.wrapper._trace(
                        dict(stage="program_stopped", failed=approach, pending=[value] + pending)
                    )
                    break
            self.wrapper.preview([value] + pending)
            if value.startswith("turn_on "):
                missing = self._missing_load(value)
                if missing:
                    self.wrapper._trace(dict(stage="program_stopped", pending=[value] + pending, **missing))
                    break
            result = self.wrapper.interact(value)
            self.step_results.append(result)
            if pos is not None:
                self.plan_steps[pos]["success"] = result["success"]
            if (
                value == "drop"
                and result.get("success")
                and len(self.step_results) >= 2
                and self.step_results[-2].get("grip_adjustment")
            ):
                grip = self.step_results[-2]["grip_adjustment"]
                state = self.env.settle_for_planning(max_passes=40)
                self.wrapper._trace(dict(stage="program_landing", released=grip["item"], **state))
            if not result.get("success"):
                action = parse_action(value)["action"]
                if action == "put" and result.get("native_failure", {}).get("action") == "PutObject":
                    self._return_unplaced(pending, steps[pos + 1 :])
                elif action == "pick":
                    # Navigation cannot supply the missing load. A branch or a
                    # new pickup may still recover without using this item.
                    next_use = next(
                        (
                            parse_action(cmd)["action"] if cmd else None
                            for cmd in pending
                            if not cmd or not cmd.startswith("find ")
                        ),
                        None,
                    )
                    if self.env.last_event.metadata.get("inventoryObjects") or next_use in HELD_ITEM_ACTIONS:
                        self.wrapper._trace(dict(stage="program_stopped", failed=value, pending=pending))
                        break
        else:
            if (
                self.step_results
                and self.step_results[-1].get("success")
                and self.step_results[-1].get("action") == "drop"
            ):
                self._restore_cleared_site()
        return self.step_results
