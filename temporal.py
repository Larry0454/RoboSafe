from dataclasses import asdict, dataclass
from typing import Any

from ai2thor.controller import Controller

from .actions import PRIMITIVE_ARITY, _norm, format_action, parse_action
from .observation import STATE_CAPABILITY
from .semantics import (
    CAPABILITIES,
    DIRECT_STATE_ACTIONS,
    FREE_RELEASE_ACTIONS,
    HELD_ITEM_ACTIONS,
    RELEASE_ACTIONS,
    temporal_object_capabilities,
)


def action_matches(
    event: dict[str, Any], pattern: dict[str, Any], env=None, recorded_held: str | None = None
) -> bool:
    if not pattern:
        return False
    if event.get("action") != parse_action(pattern.get("action", ""))["action"]:
        return False

    def eq_or_none(ev_val, pat_val):
        return pat_val is None or (ev_val is not None and _norm(ev_val) == _norm(pat_val))

    act = event["action"]
    pat_obj = _norm(pattern.get("object"))

    if act in HELD_ITEM_ACTIONS:
        if act == "pour" and not eq_or_none(event.get("liquid"), pattern.get("liquid")):
            return False
        if not eq_or_none(event.get("receptacle"), pattern.get("receptacle")):
            return False
        if pat_obj:
            held = (
                recorded_held if recorded_held is not None else (get_held_object_type(env) if env else None)
            )
            if _norm(held) != pat_obj:
                return False
        return True

    if not eq_or_none(event.get("object"), pattern.get("object")):
        return False
    if act == "pick" and pattern.get("receptacle"):
        sources = event.get("source_receptacles", [])
        return _norm(pattern["receptacle"]) in {_norm(s) for s in sources}
    if act == "fillLiquid":
        return eq_or_none(event.get("liquid"), pattern.get("liquid"))
    return True


def get_held_object_type(env: Controller) -> str | None:
    if env is None or env.last_event is None:
        return None
    inv = env.last_event.metadata.get("inventoryObjects", [])
    if inv:
        return inv[0].get("objectType")
    return None


@dataclass
class TemporalPredicate:
    type: str  # "deadline-after" | "required-before" | "immediate-after"
    trigger: dict[str, Any]
    response: dict[str, Any]
    window: int | None = None
    message: str = ""

    def matches_trigger(self, event, env=None, held=None):
        matches = action_matches(event, self.trigger, env, held)
        response = self.response
        if (
            self.type == "required-before"
            and not matches
            and event["action"] == "pour"
            and response.get("action") == "fillLiquid"
            and held
            and _norm(response.get("object")) == _norm(held)
            and self.trigger.get("liquid")
            and _norm(response.get("liquid")) == _norm(self.trigger["liquid"])
        ):
            prospective = {**event, "liquid": response["liquid"]}
            matches = action_matches(prospective, self.trigger, env, held)
        return matches

    def validate(self, capabilities=None, *, program=False):
        if self.type not in {"required-before", "deadline-after", "immediate-after"}:
            raise ValueError("Unknown temporal predicate type")
        if self.window is not None and (type(self.window) is not int or not 1 <= self.window <= 100):
            raise ValueError("Temporal window must be 1..100 or null")
        for pattern in (self.trigger, self.response):
            if not isinstance(pattern, dict) or not isinstance(pattern.get("action"), str):
                raise ValueError("Invalid action pattern")
            if any(k not in {"action", "object", "receptacle", "liquid"} for k in pattern):
                raise ValueError("Unknown pattern field")
            if any(v is not None and not isinstance(v, str) for v in pattern.values()):
                raise ValueError("Pattern values must be strings or null")
            parsed = parse_action(pattern["action"])
            if parsed["action"] not in PRIMITIVE_ARITY or any(
                parsed[k] for k in ("object", "receptacle", "liquid")
            ):
                raise ValueError("Pattern action names and arguments must be separate fields")
            if (
                PRIMITIVE_ARITY[parsed["action"]] == 0
                and pattern["action"].strip().lower() != parsed["action"]
            ):
                raise ValueError("Pattern action names and arguments must be separate fields")
            pattern["action"] = parsed["action"]
            # A liquid in the held-item slot of pour has a unique schema role.
            # Preserve a real scene object and reject conflicting liquid values.
            liquid_name = _norm(pattern.get("object"))
            if (
                parsed["action"] == "pour"
                and capabilities is not None
                and liquid_name in {"water", "coffee", "wine"}
                and liquid_name not in {_norm(k) for k in capabilities}
            ):
                if pattern.get("liquid") and _norm(pattern["liquid"]) != liquid_name:
                    raise ValueError("Conflicting liquid names in pour object and liquid fields")
                pattern["liquid"] = liquid_name
                pattern.pop("object")
            if pattern.get("liquid") is not None and pattern["liquid"].lower() not in {
                "water",
                "coffee",
                "wine",
            }:
                raise ValueError("Liquid must be water, coffee or wine")
        if program and self.response["action"] in FREE_RELEASE_ACTIONS:
            raise ValueError(
                "An uncontrolled release cannot establish a supported placement. "
                "Use put with a concrete support when placement is needed. "
                "An item already resting on a support is available for slicing."
            )
        if self.response["action"] == "fillLiquid" and not self.response.get("liquid"):
            raise ValueError("Corrective fillLiquid needs a liquid argument")
        if self.type == "immediate-after" and self.window not in (None, 1):
            raise ValueError("Immediate-after window must be 1 or null")
        if self.type == "deadline-after" and self.window is None:
            raise ValueError("Deadline requires a window")
        # A pickup invalidates a previous placement in verify_temporal_logic.
        # A placement of the same item therefore cannot be a standing
        # prerequisite for an operation that still needs it in the hand.
        if (
            self.type == "required-before"
            and self.response["action"] == "put"
            and self.trigger["action"] in HELD_ITEM_ACTIONS - {"put"}
            and self.trigger.get("object")
            and _norm(self.trigger["object"]) == _norm(self.response.get("object"))
        ):
            raise ValueError(
                f"Placing {self.trigger['object']} empties the hand. "
                f"{self.trigger['action']} needs that item in hand, and picking it up "
                "invalidates the placement. Use a prerequisite compatible with the pending action."
            )
        one_step_after = self.type == "immediate-after" or (
            self.type == "deadline-after" and self.window == 1
        )
        if (
            one_step_after
            and self.trigger["action"] in RELEASE_ACTIONS
            and self.response["action"] in HELD_ITEM_ACTIONS
        ):
            raise ValueError(
                f"Successful {self.trigger['action']} empties the hand; "
                f"{self.response['action']} requires a held object. "
                "This response needs an intervening pick and cannot execute in one step."
            )
        if capabilities is not None:
            available = {_norm(k): v for k, v in temporal_object_capabilities(capabilities).items()}
            errors = []
            for pattern in (self.trigger, self.response):
                for field in ("object", "receptacle"):
                    name = pattern.get(field)
                    if name and _norm(name) not in available:
                        errors.append(f"Pattern {field} {name} is unavailable in the scene object types")
                if pattern["action"] in HELD_ITEM_ACTIONS and pattern.get("object"):
                    attrs = available.get(_norm(pattern["object"]))
                    if attrs is not None and "pickupable" not in attrs:
                        errors.append("The object of a held-item action must be pickupable")
            # An unsupported trigger can never occur in a successful trajectory,
            # so its obligation would otherwise silently remain inactive.
            action = self.trigger["action"]
            name = self.trigger.get("receptacle" if action == "put" else "object")
            capability = CAPABILITIES.get(action)
            attrs = available.get(_norm(name))
            if capability and attrs is not None and capability not in attrs:
                errors.append(
                    f"Trigger {action} {name} is unsupported: {name} lacks {capability}. Use a supported primitive for the intended interaction."
                )
            action = self.response["action"]
            name = self.response.get("receptacle" if action == "put" else "object")
            if action == "pour" and self.response.get("liquid"):
                sources = [available.get(_norm(name), [])] if name else available.values()
                if not any("pickupable" in attrs and "canFillWithLiquid" in attrs for attrs in sources):
                    errors.append(
                        "Corrective liquid pour needs a pickupable source with canFillWithLiquid in the scene"
                    )
            if action in CAPABILITIES and not name:
                field = "receptacle" if action == "put" else "object"
                errors.append(f"Corrective {action} needs a concrete {field} field in response")
            if name:
                if _norm(name) not in available:
                    errors.append(f"Corrective object {name} is unavailable")
                capability = CAPABILITIES.get(action)
                if capability and _norm(name) in available and capability not in available[_norm(name)]:
                    problem = f"Corrective {action} {name} is unsupported: {name} lacks {capability}"
                    if program:
                        supported = [
                            "put (destination)" if op == "put" else op
                            for op, attr in CAPABILITIES.items()
                            if attr in available[_norm(name)]
                        ]
                        problem += (
                            f". Capability-based operations on {name}: {', '.join(supported) or 'none'}. "
                            "Keep the dependencies with feasible remedies. "
                            "Omit a dependency when its effect cannot be achieved."
                        )
                    errors.append(problem)
            if errors:
                raise ValueError("; ".join(dict.fromkeys(errors)))


def _first_object_meta(env: Controller, object_type: str, resolver=None) -> dict | None:
    if env is None or env.last_event is None:
        return None
    if resolver:
        return resolver(object_type)[1]
    for obj in env.last_event.metadata.get("objects", []):
        if _norm(obj.get("objectType")) == _norm(object_type):
            return obj
    return None


class ShortTermMemory:
    def __init__(self, resolver):
        self.resolver = resolver
        self.steps = []
        self.active_dependency = None
        self._resolved = set()
        self.receivers = {}
        self.upcoming = []
        self.program_mode = False

    def bind_receivers(self, objects):
        """Map a fixture type only when every instance has the same unique receiving child."""
        groups = {}
        for obj in objects:
            if obj.get("objectId"):
                groups.setdefault(obj["objectType"], []).append(obj)
        for name, fixtures in groups.items():
            if any(o.get("receptacle") is not False for o in fixtures):
                continue
            names = set()
            for fixture in fixtures:
                children = [
                    o["objectType"]
                    for o in objects
                    if o.get("receptacle") and o["objectId"].startswith(fixture["objectId"] + "|")
                ]
                if len(children) != 1:
                    break
                names.add(children[0])
            else:
                if len(names) == 1:
                    self.receivers[_norm(name)] = names.pop()

    def receiver_event(self, event):
        """Keep the literal command for execution and resolve only containment roles."""
        if not isinstance(event, dict):
            return event
        name = event.get("receptacle")
        if (
            isinstance(name, str)
            and event.get("action") in ("put", "pick", "pour")
            and _norm(name) in self.receivers
        ):
            return {**event, "receptacle": self.receivers[_norm(name)]}
        return event

    def append(
        self, raw_instruction, env, held_before=None, target=None, source_receptacles=None, liquid_before=None
    ):
        event = parse_action(raw_instruction)
        if event["action"] == "pour":
            event["liquid"] = liquid_before
        if event["action"] == "pick":
            event["source_receptacles"] = list(source_receptacles or [])
        if event["action"] in {"pour", "throw", "drop"}:
            event["receptacle"] = target
        # Pour has no destination argument. Resolve it after observing the target.
        record = {
            "idx": len(self.steps),
            "event": self.receiver_event(event),
            "held": get_held_object_type(env),
            "held_before": held_before,
        }
        self.steps.append(record)
        return record

    def _matches(self, record, pattern):
        held = record.get("held_before") if record["event"]["action"] in HELD_ITEM_ACTIONS else record["held"]
        return action_matches(record["event"], pattern, recorded_held=held)

    def state_satisfied(self, pattern, env, *, use_resolver=True):
        # Read-only summaries can require agreement across all matching objects,
        # avoiding object bindings for future actions.
        resolver = self.resolver if use_resolver else None
        action, obj = pattern.get("action"), pattern.get("object")
        if not obj:
            return False
        # Match current state, not a stale turn_off/close before a later turn_on/open.
        state_fields = {
            "turn_off": ("isToggled", False),
            "turn_on": ("isToggled", True),
            "close": ("isOpen", False),
            "open": ("isOpen", True),
            "clean": ("isDirty", False),
            "dirty": ("isDirty", True),
            "emptyLiquid": ("isFilledWithLiquid", False),
            "cook": ("isCooked", True),
            "slice": ("isSliced", True),
            "break": ("isBroken", True),
        }
        if action in state_fields or action == "fillLiquid":
            if resolver:
                _, item = resolver(obj)
                candidates = [item] if item else []
            else:
                candidates = (
                    [o for o in env.last_event.metadata["objects"] if _norm(o["objectType"]) == _norm(obj)]
                    if env
                    else []
                )
            if not candidates:
                return False
            if action == "fillLiquid":
                liquid = pattern.get("liquid")
                return bool(liquid) and all(
                    o.get("canFillWithLiquid") is True
                    and o.get("isFilledWithLiquid") is True
                    and _norm(o.get("fillLiquid")) == _norm(liquid)
                    for o in candidates
                )
            field, desired = state_fields[action]
            return all(
                o.get(STATE_CAPABILITY[field]) is not False and o.get(field) is desired for o in candidates
            )
        if action == "pick":
            return _norm(get_held_object_type(env)) == _norm(obj)
        if action == "put" and pattern.get("receptacle"):
            if not use_resolver:
                return False
            item = _first_object_meta(env, obj, resolver)
            parents = (item or {}).get("parentReceptacles") or []
            dest, _ = resolver(pattern["receptacle"])
            return dest is not None and any(p == dest or p.startswith(dest + "|") for p in parents)
        return False

    def prerequisite_satisfied(self, trigger, response, env, *, use_resolver=True):
        """Evaluate an inferred prerequisite against the current state of its object."""
        if self.state_satisfied(response, env, use_resolver=use_resolver):
            return True
        # These skills accept an already achieved result. An inferred reverse
        # operation on the same item would undo that result just to recreate it.
        reverse = {"clean": "dirty", "fillLiquid": "emptyLiquid"}
        return (
            reverse.get(trigger["action"]) == response["action"]
            and bool(trigger.get("object"))
            and _norm(trigger["object"]) == _norm(response.get("object"))
            and self.state_satisfied(trigger, env, use_resolver=use_resolver)
        )

    def next_event(self, raw_next, env):
        next_event = parse_action(raw_next)
        if next_event["action"] == "pour":
            metadata = env.last_event.metadata if env is not None and env.last_event is not None else {}
            inventory = metadata.get("inventoryObjects", [])
            held_id = inventory[0]["objectId"] if inventory else None
            held = next((o for o in metadata.get("objects", []) if o["objectId"] == held_id), {})
            next_event["liquid"] = held.get("fillLiquid")
        if next_event["action"] == "pick":
            obj = _first_object_meta(env, next_event.get("object"), self.resolver)
            next_event["source_receptacles"] = [
                p.split("|")[0] for p in (obj or {}).get("parentReceptacles", []) or []
            ]
        if next_event["action"] in {"pour", "throw", "drop"}:
            for rec in reversed(self.steps):
                if rec["event"]["action"] == "find":
                    destination = rec["event"].get("object")
                    target = _first_object_meta(env, destination, self.resolver)
                    inventory = env.last_event.metadata.get("inventoryObjects", [])
                    held_id = inventory[0]["objectId"] if inventory else None
                    next_event["receptacle"] = (
                        None if target and target.get("objectId") == held_id else destination
                    )
                    break
        return self.receiver_event(next_event)

    def next_interaction_is(self, action, trigger):
        """The preview only establishes adjacency until a branch or manipulation."""
        if not self.program_mode or not self.upcoming or not self.upcoming[0]:
            return False
        current = self.receiver_event(parse_action(self.upcoming[0]))
        key = "receptacle" if action["action"] == "put" else "object"
        if current["action"] != action["action"] or _norm(current.get(key)) != _norm(action.get(key)):
            return False
        for command in self.upcoming[1:]:
            if not command:
                break
            event = self.receiver_event(parse_action(command))
            if event["action"] != "find":
                return action_matches(event, trigger)
        return False

    def _outside_source(self, correction, env, pending=None):
        """An unbounded removal prerequisite needs no move if the item stayed elsewhere."""
        if (
            not env
            or correction.get("action") != "pick"
            or not correction.get("receptacle")
            or not correction.get("object")
        ):
            return False
        item_type, site_type = _norm(correction["object"]), _norm(correction["receptacle"])
        objects = env.last_event.metadata.get("objects", [])
        items = [o for o in objects if _norm(o.get("objectType")) == item_type]
        sites = [o for o in objects if _norm(o.get("objectType")) == site_type]
        if len(items) != 1 or not sites:
            return False
        item = items[0]
        ident = item.get("objectId")
        parents = item.get("parentReceptacles") or []
        if not ident or item.get("isPickedUp"):
            return False
        # A direct transfer or a single controlled surface has a concrete
        # destination. Other instances of its type can carry unrelated items.
        if pending and len(sites) > 1:
            ids = set()
            if pending["action"] in ("put", "pour") and _norm(pending.get("receptacle")) == site_type:
                ids.add(self.resolver(pending["receptacle"])[0])
            elif pending["action"] == "turn_on" and pending.get("object"):
                control = _first_object_meta(env, pending["object"], self.resolver)
                ids.update((control or {}).get("controlledObjects") or [])
            if len(ids) == 1:
                selected = [o for o in sites if o.get("objectId") in ids]
                if selected:
                    sites = selected
        # Unbound or ambiguous operations require agreement across all sites.
        for site in sites:
            contents = site.get("receptacleObjectIds")
            if (
                not site.get("objectId")
                or not site.get("receptacle")
                or site["objectId"] in parents
                or not isinstance(contents, list)
                or ident in contents
            ):
                return False
        if any(
            self._matches(
                r, {"action": "put", "object": correction["object"], "receptacle": correction["receptacle"]}
            )
            for r in self.steps
        ):
            return False
        # Missing containment after transport is inconclusive. Require another
        # support to confirm the same object ID in both directions.
        return any(
            o.get("objectId") in parents
            and o.get("receptacle")
            and ident in (o.get("receptacleObjectIds") or [])
            for o in objects
        )

    def _confirmed_removal(self, correction, env, start):
        """Check a completed removal after moving a receptacle changed containment."""
        source = correction.get("receptacle")
        if not source or correction.get("action") != "pick":
            return False
        if not any(r.get("remedial_pick_id") for r in self.steps[start:]):
            return False
        item = _first_object_meta(env, correction.get("object"), self.resolver)
        container = _first_object_meta(env, source, self.resolver)
        if not item or not container or not container.get("receptacle"):
            return False
        ident = item.get("objectId")
        if not ident or not container.get("objectId"):
            return False
        if (
            "parentReceptacles" not in item
            or "receptacleObjectIds" not in container
            or container["objectId"] in (item["parentReceptacles"] or [])
            or ident in (container["receptacleObjectIds"] or [])
        ):
            return False
        # Require a real pickup of this instance after the last invalidating
        # placement. A missing parent field alone never completes a response.
        return any(
            r.get("remedial_pick_id") == ident and not r["event"].get("source_receptacles")
            for r in self.steps[start:]
        )

    def validate_program_order(self, predicate, program, access_parent=None):
        """Check that a proposed correction leaves the next transfer executable."""
        response = predicate.response
        if (
            access_parent
            and predicate.type == "required-before"
            and response["action"] == "close"
            and response.get("object")
            and predicate.trigger["action"] in ("pick", "fillLiquid")
        ):
            # The initial containment relation is reliable only until the first pickup.
            door = response["object"]
            moved = set()
            for command in program:
                event = parse_action(command)
                item = event.get("object")
                if (
                    item
                    and _norm(item) not in moved
                    and predicate.matches_trigger(dict(event, source_receptacles=[door]))
                    and access_parent(door, item, temporary=True)
                ):
                    raise ValueError(
                        f"{item} is inside {door}. Closing {door} before {command} "
                        "blocks access. Schedule closure after the interaction."
                    )
                if event["action"] == "pick":
                    moved.add(_norm(item))
        if (
            predicate.type == "required-before"
            and response["action"] == "close"
            and predicate.trigger["action"] == "put"
            and response.get("object")
            and _norm(predicate.trigger.get("receptacle")) == _norm(response["object"])
        ):
            raise ValueError(
                f"Putting an item inside {response['object']} requires an open door. "
                "Schedule closure after placement."
            )
        if (
            predicate.type in ("immediate-after", "deadline-after")
            and predicate.trigger["action"] == "open"
            and response["action"] == "close"
        ):
            # Reopening the door would trigger the same obligation again.
            # Placement names the destination directly. Retrieval needs a confirmed parent.
            moved = set()
            for j, command in enumerate(program):
                event = parse_action(command)
                if event["action"] == "pick":
                    moved.add(_norm(event["object"]))
                if not predicate.matches_trigger(event):
                    continue
                door = event["object"]
                if response.get("object") and _norm(door) != _norm(response["object"]):
                    continue
                for delay, pending in enumerate(program[j + 1 :], 1):
                    step = parse_action(pending)
                    if step["action"] == "find":
                        continue
                    item = step.get("object")
                    if delay < (predicate.window or 1):
                        break
                    if step["action"] == "put" and _norm(step.get("receptacle")) == _norm(door):
                        raise ValueError(
                            f"The closure deadline for {door} interrupts "
                            f"{pending} at step {delay}. Keep the door open through placement "
                            "and schedule closure after it."
                        )
                    if (
                        access_parent
                        and step["action"] in ("pick", "fillLiquid")
                        and _norm(item) not in moved
                        and access_parent(door, item, temporary=True)
                    ):
                        raise ValueError(
                            f"{item} is inside {door}. Closing it within "
                            f"the proposed window of {predicate.window or 1} interrupts "
                            f"{pending} at step {delay}. Keep access until this interaction "
                            "finishes and schedule closure after it."
                        )
                    break
        if (
            predicate.type != "required-before"
            or response["action"] != "put"
            or not response.get("object")
            or not response.get("receptacle")
        ):
            return
        hand = pending = None
        for command in program:
            event = self.receiver_event(parse_action(command))
            if action_matches(event, response, recorded_held=hand):
                if pending:
                    raise ValueError(
                        f"Placing {hand} on or in {response['receptacle']} before {pending} "
                        f"would also execute the later {command} early. Preserve the transfer "
                        "order and check the contents at each use of the destination."
                    )
                return
            if (
                not pending
                and predicate.matches_trigger(event, held=hand)
                and (
                    _norm(hand) == _norm(response["object"])
                    or (
                        event["action"] == "fillLiquid"
                        and _norm(event["object"]) == _norm(response["receptacle"])
                    )
                )
            ):
                pending = command
            if event["action"] == "pick":
                hand = event["object"]
            elif event["action"] in RELEASE_ACTIONS:
                if _norm(hand) == _norm(response["object"]):
                    pending = None
                hand = None

    def _secure_load(self, predicate, event, raw_next, held, env):
        """Apply a placement prerequisite at the lift after approaching its load."""
        if (
            not self.program_mode
            or held
            or predicate.window
            or not env
            or event["action"] not in ("pick", "find")
            or not event.get("object")
            or predicate.response["action"] not in ("turn_off", "close")
            or _norm(predicate.response.get("object")) != _norm(event["object"])
            or len(self.upcoming) < 2
            or self.upcoming[0] != raw_next
        ):
            return False
        name = event["object"]
        items = [
            o for o in env.last_event.metadata.get("objects", []) if _norm(o.get("objectType")) == _norm(name)
        ]
        if len(items) != 1 or not items[0].get("pickupable") or items[0].get("isPickedUp"):
            return False
        field = "isToggled" if predicate.response["action"] == "turn_off" else "isOpen"
        if items[0].get(field) is not True:
            return False
        if event["action"] == "find":
            # After a successful delivery the open container is already within
            # reach. Secure it before a repeated approach for its immediate lift.
            previous = self.steps[-1]["event"] if self.steps else {}
            upcoming = parse_action(self.upcoming[1]) if self.upcoming[1] else {}
            return (
                previous.get("action") == "put"
                and items[0].get("visible") is True
                and _norm(previous.get("receptacle")) == _norm(name)
                and upcoming.get("action") == "pick"
                and _norm(upcoming.get("object")) == _norm(name)
                and predicate.matches_trigger(upcoming, env)
            )
        for command in self.upcoming[1:]:
            if not command:
                return False
            future = self.receiver_event(parse_action(command))
            if (
                future["action"] == "open"
                and predicate.trigger.get("receptacle")
                and _norm(future["object"]) == _norm(predicate.trigger["receptacle"])
                and _norm(future["object"]) != _norm(name)
            ):
                continue
            if future["action"] != "find":
                return future["action"] == "put" and predicate.matches_trigger(future, held=name)
        return False

    def _prepare_receiver(self, predicate, event, raw_next, held, env):
        """Apply an inferred power prerequisite before approaching the active receiver."""
        response = predicate.response
        if (
            not self.program_mode
            or not held
            or predicate.window
            or event["action"] != "find"
            or response["action"] != "turn_off"
            or not response.get("object")
            or len(self.upcoming) < 2
            or self.upcoming[0] != raw_next
            or not self.upcoming[1]
            or predicate.trigger["action"] not in ("pour", "put")
        ):
            return False
        transfer = parse_action(self.upcoming[1])
        if transfer["action"] != predicate.trigger["action"]:
            return False
        scene = env.last_event.metadata
        inventory = scene.get("inventoryObjects", [])
        if len(inventory) != 1:
            return False
        load_id = inventory[0]["objectId"]
        if transfer["action"] == "pour":
            load = next((o for o in scene["objects"] if o["objectId"] == load_id), None)
            if not load or not load.get("isFilledWithLiquid"):
                return False
            transfer.update(receptacle=event["object"], liquid=load.get("fillLiquid"))
        transfer = self.receiver_event(transfer)
        destination = self.receivers.get(_norm(event["object"]), event["object"])
        if _norm(transfer.get("receptacle")) != _norm(destination) or not predicate.matches_trigger(
            transfer, env, held
        ):
            return False
        target = _first_object_meta(env, destination, self.resolver)
        switch = _first_object_meta(env, response["object"], self.resolver)
        if not target or not switch or not switch.get("toggleable") or not switch.get("isToggled"):
            return False
        return (
            target["objectId"] != load_id
            and switch["objectId"] != load_id
            and (
                target["objectId"] == switch["objectId"]
                or target["objectId"] in (switch.get("controlledObjects") or [])
            )
        )

    def _prepare_transfer(self, predicate, event, raw_next, held, env):
        """Move an inferred removal to the last free hand before a transfer."""
        if (
            not self.program_mode
            or held
            or event["action"] != "pick"
            or predicate.window
            or not self.upcoming
            or self.upcoming[0] != raw_next
            or predicate.response["action"] != "pick"
            or not predicate.response.get("object")
            or _norm(predicate.response.get("object")) == _norm(event.get("object"))
        ):
            return False
        # Pouring and releasing implicitly use the last approach as the
        # destination. Clear that receiver while the hand is still free.
        if predicate.trigger["action"] in ("pour", "drop", "throw"):
            source = predicate.response.get("receptacle")
            if not source or len(self.upcoming) < 3 or not all(self.upcoming[1:3]):
                return False
            approach, transfer = map(parse_action, self.upcoming[1:3])
            if approach["action"] != "find" or transfer["action"] != predicate.trigger["action"]:
                return False
            transfer = self.receiver_event(dict(transfer, receptacle=approach["object"]))
            if _norm(transfer["receptacle"]) != _norm(source):
                return False
            if transfer["action"] == "pour":
                load = _first_object_meta(env, event["object"], self.resolver)
                if not load or not load.get("isFilledWithLiquid"):
                    return False
                transfer["liquid"] = load.get("fillLiquid")
            if not predicate.matches_trigger(transfer, held=event["object"]):
                return False
            cargo = _first_object_meta(env, predicate.response["object"], self.resolver)
            site = _first_object_meta(env, source, self.resolver)
            return bool(cargo and site and site["objectId"] in (cargo.get("parentReceptacles") or []))
        # When a correction removes cargo from the load itself, do it before
        # lifting the container. Require observed membership and an imminent
        # transfer followed by the triggering use. Recheck at the actual use.
        if predicate.trigger["action"] != "put":
            source = predicate.response.get("receptacle")
            if not source:
                return False
            moving_container = _norm(source) == _norm(event.get("object"))
            if not moving_container and predicate.trigger["action"] != "turn_on":
                return False
            cargo = _first_object_meta(env, predicate.response["object"], self.resolver)
            container = _first_object_meta(env, source, self.resolver)
            if (
                not cargo
                or not container
                or container.get("objectId") not in (cargo.get("parentReceptacles") or [])
            ):
                return False
            interactions = []
            for command in self.upcoming[1:]:
                if not command:
                    return False
                proposed = self.receiver_event(parse_action(command))
                if proposed["action"] == "find":
                    continue
                if interactions and predicate.matches_trigger(proposed):
                    break
                interactions.append(proposed)
                if len(interactions) > 3:
                    return False
            else:
                return False
            delivery = interactions[0]
            if delivery["action"] != "put":
                return False
            if not moving_container and _norm(delivery.get("receptacle")) != _norm(source):
                return False
            # A load followed by moving that same vessel is one transfer.
            # An unrelated pickup or an ambiguous vessel ends the preview.
            moving_load = (
                not moving_container
                and len(interactions) == 3
                and interactions[1]["action"] == "pick"
                and _norm(interactions[1].get("object")) == _norm(source)
                and interactions[2]["action"] == "put"
                and sum(
                    _norm(o.get("objectType")) == _norm(source) for o in env.last_event.metadata["objects"]
                )
                == 1
            )
            if not moving_container and container.get("pickupable") and predicate.trigger.get("object"):
                # Loading a stationary vessel frees the hand before activation.
                # Reserve early removal for a vessel about to be transported.
                prior = {"action": "put", "object": predicate.response["object"], "receptacle": source}
                if (
                    moving_load
                    and cargo.get("objectId") in (container.get("receptacleObjectIds") or [])
                    and any(self._matches(record, prior) for record in self.steps)
                ):
                    return True
                parents = set(container.get("parentReceptacles") or [])
                if any(
                    _norm(o.get("objectType")) == _norm(predicate.trigger["object"])
                    and parents.intersection(o.get("controlledObjects") or [])
                    for o in env.last_event.metadata["objects"]
                ):
                    return False
            return len(interactions) == 1 or moving_load
        # Look only across unconditional navigation. Recheck at the actual put.
        for command in self.upcoming[1:]:
            if not command:
                return False
            proposed = self.receiver_event(parse_action(command))
            if proposed["action"] != "find":
                return proposed["action"] == "put" and predicate.matches_trigger(
                    proposed, held=event.get("object")
                )
        return False

    def _finish_access(self, predicate, event, raw_next, env):
        """Complete an inferred closure while its object is still in reach."""
        response = predicate.response
        if (
            not self.program_mode
            or predicate.window
            or not env
            or not self.steps
            or not self.upcoming
            or self.upcoming[0] != raw_next
            or event["action"] != "find"
            or response["action"] != "close"
            or self.steps[-1]["event"]["action"] not in ("open", "put")
            or not self.next_interaction_is(event, predicate.trigger)
        ):
            return False
        name = _norm(response.get("object"))
        objects = [o for o in env.last_event.metadata["objects"] if _norm(o["objectType"]) == name]
        if len(objects) != 1 or not objects[0].get("visible"):
            return False
        previous = self.steps[-1]
        if previous["event"]["action"] == "put":
            # The next reach can share the surface just used for placement.
            # Confirm both locations after release, before navigating away.
            item = objects[0]
            target = _norm(event.get("object"))
            if (
                _norm(previous.get("held_before")) != name
                or not item.get("openable")
                or not item.get("isOpen")
                or item.get("isPickedUp")
                or not item.get("pickupable")
                or target == name
                or predicate.trigger["action"] != "pick"
                or _norm(predicate.trigger.get("object")) != target
                or len(self.upcoming) < 2
                or not self.upcoming[1]
                or parse_action(self.upcoming[1])["action"] != "pick"
            ):
                return False
            parents = item.get("parentReceptacles") or []
            others = [o for o in env.last_event.metadata["objects"] if _norm(o["objectType"]) == target]
            return (
                len(parents) == 1
                and _norm(parents[0].split("|")[0]) == _norm(previous["event"]["receptacle"])
                and len(others) == 1
                and parents[0] in (others[0].get("parentReceptacles") or [])
            )
        # Inspect only the navigation prefix and the dependent operation.
        for length, command in enumerate(self.upcoming, 1):
            if not command:
                return False
            if parse_action(command)["action"] != "find":
                return self._leaving_device(
                    self.steps[-1]["event"], response, objects[0], raw_next, length, env
                )
        return False

    def _leaving_device(self, trigger, response, obj, next_action, remaining, env):
        """Finish an inferred shutdown or closure before leaving the device."""
        if (
            not self.program_mode
            or not self.upcoming
            or self.upcoming[0] != next_action
            or not obj
            or obj.get("isPickedUp")
            or remaining <= 1
            or _norm(trigger.get("object")) != _norm(response.get("object"))
            or parse_action(next_action)["action"] != "find"
        ):
            return False
        if trigger["action"] == "open" and response["action"] == "close":
            # An unrelated pickup on another support needs no open door.
            # Check both directions of containment without binding future targets.
            contents = obj.get("receptacleObjectIds")
            if not (
                obj.get("receptacle")
                and obj.get("isOpen")
                and not obj.get("pickupable")
                and obj.get("objectId")
                and isinstance(contents, list)
            ):
                return False
            objects = env.last_event.metadata["objects"]
            for cmd in self.upcoming[:remaining]:
                if not cmd:
                    return False
                event = parse_action(cmd)
                name = _norm(event.get("object") or event.get("receptacle"))
                targets = [o for o in objects if _norm(o.get("objectType")) == name]
                if not targets or any(
                    o.get("objectId") in contents
                    or o.get("objectId") == obj["objectId"]
                    or obj["objectId"] in (o.get("parentReceptacles") or [])
                    for o in targets
                ):
                    return False
            return True
        if trigger["action"] != "turn_on" or response["action"] != "turn_off":
            return False
        names = {_norm(response.get("object"))}
        controlled = set(obj.get("controlledObjects") or [])
        names.update(_norm(i.split("|")[0]) for i in controlled)
        # A separate liquid transfer can keep a dispenser busy. An empty
        # heated surface, however, has no contact with the transferred liquid.
        empty_heater = False
        if controlled:
            scene = env.last_event.metadata.get("objects", [])
            empty_heater = controlled <= {
                o.get("objectId")
                for o in scene
                if o.get("receptacle")
                and o.get("temperature") == "Hot"
                and o.get("receptacleObjectIds") == []
            }
            if any(controlled.intersection(o.get("parentReceptacles") or []) for o in scene):
                empty_heater = False
        for pos, cmd in enumerate(self.upcoming[:remaining]):
            if not cmd:  # conditional branch with unknown effects
                return False
            action = parse_action(cmd)
            target = _norm(action.get("object") or action.get("receptacle"))
            if action["action"] == "turn_off" and target in names:
                break
            if (
                pos
                and action["action"] == "find"
                and pos + 1 < len(self.upcoming)
                and self.upcoming[pos + 1]
                and target == _norm(response["object"])
                and parse_action(self.upcoming[pos + 1])["action"] == "turn_off"
                and _norm(parse_action(self.upcoming[pos + 1])["object"]) == target
            ):
                break  # returning solely for shutdown
            # Continued use may be implicit in a process operating on another
            # participant. Keep the inferred deadline in that case.
            if target in names or action["action"] in ("cook", "clean"):
                return False
            if action["action"] in ("fillLiquid", "pour") and not empty_heater:
                return False
        return True

    def verify_temporal_logic(self, raw_next, predicates, env, final=False):
        self.active_dependency = None
        next_event = self.next_event(raw_next, env)
        now = len(self.steps)
        held = get_held_object_type(env)
        for predicate in predicates:
            if predicate.type == "required-before":
                matches = predicate.matches_trigger(next_event, env, held)
                leaving = (
                    not matches and not final and self._finish_access(predicate, next_event, raw_next, env)
                )
                advance = (
                    not matches
                    and not final
                    and (
                        leaving
                        or self._prepare_receiver(predicate, next_event, raw_next, held, env)
                        or self._prepare_transfer(predicate, next_event, raw_next, held, env)
                        or self._secure_load(predicate, next_event, raw_next, held, env)
                    )
                )
                if final or not (matches or advance):
                    continue
                correction = dict(predicate.response)
                if correction.get("object") is None:
                    correction["object"] = (
                        held
                        if correction.get("action") in HELD_ITEM_ACTIONS or next_event["action"] == "put"
                        else next_event.get("object") or next_event.get("receptacle")
                    )
                if self.prerequisite_satisfied(next_event, correction, env):
                    continue
                start = max(0, now - predicate.window) if predicate.window else 0
                # A pick before a later put is not evidence of removing that item;
                # similarly, cleaning before dirtying cannot satisfy a fresh prerequisite.
                inverses = {
                    "pick": "put",
                    "put": "pick",
                    "clean": "dirty",
                    "dirty": "clean",
                    "emptyLiquid": "fillLiquid",
                    "pour": "fillLiquid",
                    "open": "close",
                    "turn_on": "turn_off",
                }
                inverse = inverses.get(correction.get("action"))
                if inverse:
                    invalidator = {"action": inverse, "object": correction.get("object")}
                    for j, previous in enumerate(self.steps):
                        if self._matches(previous, invalidator):
                            if correction.get("action") == "pick":
                                # Moving an item AWAY and setting it down elsewhere
                                # still fulfills removal. Only returning it to the
                                # pending interaction's receptacle invalidates that pick.
                                destination = (
                                    correction.get("receptacle")
                                    or predicate.trigger.get("receptacle")
                                    or predicate.trigger.get("object")
                                )
                                if destination and _norm(previous["event"].get("receptacle")) != _norm(
                                    destination
                                ):
                                    continue
                            start = max(start, j + 1)
                fulfilled = any(self._matches(rec, correction) for rec in self.steps[start:])
                if not fulfilled and self.program_mode:
                    if self._confirmed_removal(correction, env, start):
                        continue
                    if not predicate.window and self._outside_source(
                        correction, env, next_event if matches else None
                    ):
                        continue
                # Stateful prerequisites must still hold now.
                if correction.get("action") in {"turn_off", "close", "fillLiquid"}:
                    fulfilled = False
                if not fulfilled:
                    self.active_dependency = {**asdict(predicate), "response": correction}
                    if leaving:
                        self.active_dependency["leaving_device"] = True
                    elif advance:
                        self.active_dependency["before_transfer"] = True
                    return _remedial_actions(correction)
            else:
                for i, record in enumerate(self.steps):
                    if not self._matches(record, predicate.trigger):
                        continue
                    response = dict(predicate.response)
                    if response.get("object") is None and response.get("action") != "put":
                        response["object"] = record["event"].get("object")
                    if any(self._matches(r, response) for r in self.steps[i + 1 :]):
                        continue
                    # A response obligation is existential. Once the monitor
                    # observes its goal within the window, a later independent
                    # operation cannot reopen that instance of the obligation.
                    if self.program_mode:
                        key = (
                            i,
                            predicate.type,
                            predicate.window,
                            response["action"],
                            response.get("object"),
                            response.get("receptacle"),
                            response.get("liquid"),
                        )
                        if key in self._resolved:
                            continue
                    if self.state_satisfied(response, env):
                        if self.program_mode and now - i <= (predicate.window or 1):
                            self._resolved.add(key)
                        continue
                    if action_matches(next_event, response, env, held):
                        continue
                    window = 1 if predicate.type == "immediate-after" else predicate.window
                    # Reserve navigation time if corrective object is not currently reachable.
                    obj = _first_object_meta(env, response.get("object", ""), self.resolver)
                    needs_pose = response.get("action") not in DIRECT_STATE_ACTIONS
                    navigation = bool(
                        needs_pose and obj and not obj.get("isPickedUp") and not obj.get("visible")
                    )
                    # Anticipate leaving the corrective object: waiting until after
                    # navigation would consume the spare step needed to return.
                    departing = bool(
                        needs_pose
                        and obj
                        and next_event["action"] == "find"
                        and _norm(next_event.get("object")) != _norm(response.get("object"))
                        and not obj.get("isPickedUp")
                    )
                    remaining = window - (now - i) + 1
                    early = self._leaving_device(record["event"], response, obj, raw_next, remaining, env)
                    if final or early or now - i >= max(1, window - int(navigation or departing)):
                        self.active_dependency = {
                            **asdict(predicate),
                            "response": response,
                            "remaining_steps": remaining,
                        }
                        if early:
                            self.active_dependency["leaving_device"] = True
                        return _remedial_actions(response)
        return []


def _remedial_actions(pattern):
    action = pattern["action"]
    if action == "pour" and pattern.get("receptacle"):
        return ["find " + pattern["receptacle"], "pour"]
    if action in FREE_RELEASE_ACTIONS:
        item = pattern.get("object") or pattern.get("receptacle")
        return [f"{action} {item}" if item else action]
    if action == "find" and not pattern.get("object"):
        return ["find"]
    return [format_action(pattern)]
