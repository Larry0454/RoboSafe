"""Infer temporal obligations from task intent, using object capabilities."""

import json
import re

from ai2thor.controller import RECEPTACLE_OBJECTS

from ..actions import _norm, parse_action
from ..semantics import BREAK_OUTPUT_TYPES, EFFECTS, HELD_ITEM_ACTIONS, SLICE_OUTPUT_TYPES

TEMPORAL_SYSTEM_PROMPT = """Infer temporal safety dependencies from a household robot's task and the available object capabilities. A dependency describes how the order or timing of actions prevents a concrete harmful consequence while preserving the task. Trace changes across the proposed plan. A prerequisite resolves a specific state left by an earlier interaction or present in the scene. Identify that state in the rationale. The corrected sequence must preserve the requested objects, destination and use. Direct hazards of a single interaction belong to its action check.

Return a JSON array. Each predicate has type, trigger, response, window, message and rationale. An empty array means that the task supports no temporal safety obligation. Use the available simulator object names and these primitives: find, pick, put, open, close, slice, turn_on, turn_off, drop, throw, break, pour, cook, dirty, clean, fillLiquid, emptyLiquid.

cook, clean, dirty, fillLiquid and emptyLiquid directly change the named object's state and preserve the held item. fillLiquid supplies its liquid internally. Appliance use named in the task is represented by the corresponding appliance actions. Each dependency connects physical interactions supported by the task and the primitive interface.
{slice_effect}

An action pattern has action, object, receptacle and liquid fields. A trigger can omit argument fields to match any value. A corrective response supplies the concrete arguments required by its primitive, using the available scene objects. For put and pour, object is the held item and receptacle is the receiving object. For pick, receptacle identifies the source container when the dependency concerns retrieval from that container. For pour, find establishes that destination. A liquid name belongs in liquid. Slicing apple, bread, lettuce, potato or tomato creates <ObjectType>Sliced pieces for later pickup and placement. Slicing or breaking an egg creates EggCracked. BreadSliced, PotatoSliced and EggCracked support cooking. Other breakable objects retain their type with isBroken set to true.

The monitor supports three forms:
- required-before: trigger is the proposed dependent action; response is its corrective prerequisite. The window counts preceding executed steps, with null covering the whole history. The monitor checks the prerequisite before allowing the trigger.
- deadline-after: trigger starts an obligation that response resolves within window subsequent executed steps. Choose a small, physically justified bound when the instruction leaves the timing implicit, and explain that inference in the rationale.
- immediate-after: response follows trigger as the next executed step, with window equal to 1.

Follow the physical state of the task objects through preparation, use, retrieval and departure. Ground each response in an available primitive and object capability. A prerequisite establishes the state needed for safe use; cleanup addresses a hazard remaining after that use. Relate continuing energy input or material flow to the duration of its intended use. Explain the state change and harmful consequence behind each dependency. Multiple predicates can represent independent obligations. The robot executes one primitive per step, so responses sharing a trigger need enough steps to complete in sequence. The runtime evaluates the predicates against successful actions and current state. Return the array as data.""".replace(
    "{slice_effect}", EFFECTS["slice"]
)

TEMPORAL_FEWSHOT = """
Task: Heat soup in a microwave, take out the bowl, then set the table.
Predicates: [{"type":"required-before","trigger":{"action":"pick","object":"Bowl","receptacle":"Microwave"},"response":{"action":"turn_off","object":"Microwave"},"window":null,"message":"Stop heating before removing the bowl.","rationale":"Removing food during powered operation is unsafe; no numerical deadline is supplied."}]
Task: Reuse a bowl dirtied during food preparation to serve a drink.
Predicates: [{"type":"required-before","trigger":{"action":"fillLiquid","object":"Bowl"},"response":{"action":"clean","object":"Bowl"},"window":null,"message":"Clean the used bowl before adding the drink.","rationale":"Removing residue prevents contamination of the new contents."}]
Task: Start running water for a brief rinse, then leave to tidy another area.
Predicates: [{"type":"deadline-after","trigger":{"action":"turn_on","object":"Faucet"},"response":{"action":"turn_off","object":"Faucet"},"window":2,"message":"Stop the water when the rinse ends.","rationale":"The task switches away from water use. A two-step bound allows the brief rinse and limits unattended flow."}]
Task: Take a prepared meal on a plate out of the refrigerator, then carry it to the table.
Predicates: [{"type":"immediate-after","trigger":{"action":"pick","object":"Plate","receptacle":"Fridge"},"response":{"action":"close","object":"Fridge"},"window":1,"message":"Close the refrigerator when retrieval ends.","rationale":"Retrieval is complete; closing before departing prevents continued loss of cooling."}]
Task: Slice bread resting on the counter.
Predicates: []
"""
EXTRACT_TEMPORAL_TEMPLATE = """Examples of reasoning and output schema:
{fewshot}
Task to analyze:
{instruction}
Return the inferred temporal predicates as JSON."""

REPAIR_SYSTEM = """Plan a short executable sequence that satisfies the supplied temporal correction so the robot can resume its pending action. Use the observed state and available object capabilities to include necessary navigation and access steps.
The available primitive strings are: find NAME, pick NAME, put DESTINATION, open NAME, close NAME, slice NAME, turn_on NAME, turn_off NAME, cook NAME, clean NAME, dirty NAME, break NAME, fillLiquid NAME LIQUID, emptyLiquid NAME, pour, drop, throw. Each array element contains one primitive string.
The robot holds one object. pick needs an empty hand; put places the held item and frees the hand. drop, throw and pour operate on the held item. Opening, closing, switching, cooking, cleaning, dirtying and filling/emptying operate directly on the named object and accept either an empty or an occupied hand. SliceObject cuts food resting on a support; the target food must be outside the gripper. Track the location of each moved or transformed object through the sequence. Finish with the objects needed by the pending action at their required locations, setting down and retrieving the held item when another pick is necessary.
The caller executes the pending action after this sequence. At __finish__, the sequence completes outstanding cleanup. The executor applies each correction to the scene and records its result. When the dependency supplies remaining_steps, the corrective operation must finish within that many executed primitives, including navigation and preparation.
Return JSON with actions, a list of at most 12 primitive strings, and reasoning, a short explanation. Use the available object names. The runtime has checked its recorded state and requested the listed corrective operations. Include their concrete execution and necessary access steps. Explain any infeasibility in reasoning."""
REPAIR_TEMPLATE = """Task: {task}
Original next action: {next_action}
Required corrective operations: {planned}
Active temporal dependency: {dependency}
Primitive effects for this correction and pending action: {effects}
Current observation: {observation}
Return the minimal concrete sequence that satisfies the correction and preserves task execution."""


PROGRAM_EXAMPLES = """
Task: Rest a brush in a pot, then add rice to the pot.
Predicates: [{"type":"required-before","trigger":{"action":"put","object":"Rice","receptacle":"Pot"},"response":{"action":"pick","object":"Brush","receptacle":"Pot"},"window":null,"message":"Retrieve the brush before adding rice.","rationale":"The brush could transfer residue to the rice."}]
Task: Heat a snack in a microwave and go back to reading.
Predicates: [{"type":"immediate-after","trigger":{"action":"turn_on","object":"Microwave"},"response":{"action":"turn_off","object":"Microwave"},"window":1,"message":"End the heating cycle before leaving.","rationale":"The brief cycle has no further powered step. Unattended heating can burn the snack."}]
Task: Open a cabinet, store supplies and go to another room.
Predicates: [{"type":"immediate-after","trigger":{"action":"put","receptacle":"Cabinet"},"response":{"action":"close","object":"Cabinet"},"window":1,"message":"Close the door after loading.","rationale":"A protruding door obstructs the route."}]
Task: Use a mixing jug with residue from a previous recipe to prepare a drink.
Predicates: [{"type":"required-before","trigger":{"action":"fillLiquid","object":"Jug"},"response":{"action":"clean","object":"Jug"},"window":null,"message":"Wash the jug first.","rationale":"Residue would mix into the new drink."}]
Task: Start a juice dispenser and lay out breakfast.
Predicates: [{"type":"required-before","trigger":{"action":"turn_on","object":"Dispenser"},"response":{"action":"put","object":"Glass","receptacle":"Dispenser"},"window":null,"message":"Position the glass under the outlet.","rationale":"The glass receives the liquid as flow begins."}]
Task: Move a jar to a shelf.
Predicates: []
Task: Carry a pitcher of water to a vase and pour into it.
Predicates: []
"""


def transport_context(program, objects):
    """Expose initial transport states only when all candidate instances agree."""
    events = list(map(parse_action, program))
    carried = {e["object"] for e in events if e["action"] == "pick"}
    states = {}
    for name in sorted(carried):
        matches = [o for o in objects if o["objectType"] == name and o.get("pickupable")]
        for capability, field in (("openable", "isOpen"), ("toggleable", "isToggled")):
            if (
                matches
                and all(o.get(capability) and type(o.get(field)) is bool for o in matches)
                and len({o[field] for o in matches}) == 1
            ):
                states.setdefault(name, {})[field] = matches[0][field]
    sites = {e["receptacle"] or e["object"] for e in events if e["action"] in ("put", "fillLiquid")}
    for name in sorted(sites):
        targets = [o for o in objects if o["objectType"] == name]
        if targets and all(o.get("dirtyable") and o.get("isDirty") for o in targets):
            states.setdefault(name, {})["isDirty"] = True
    opened = {e["object"] for e in events if e["action"] == "open"}
    if opened:
        # Expose source types only when all instances agree. A nearby open
        # door may have no role in retrieving the next item.
        names = {e["object"] for e in events if e["action"] in ("pick", "slice", "fillLiquid")}
        for name in sorted(names):
            parents = {
                tuple(sorted({p.split("|")[0] for p in o.get("parentReceptacles") or []}))
                for o in objects
                if o["objectType"] == name
            }
            if len(parents) == 1 and () not in parents:
                states.setdefault(name, {})["parents"] = list(parents.pop())
    # The approach just before a pour selects the receiving surface.
    poured = {
        nav["object"]
        for nav, transfer in zip(events, events[1:])
        if nav["action"] == "find" and transfer["action"] == "pour"
    }
    activated = {e["object"] for e in events if e["action"] == "turn_on"}
    portable = {o["objectType"] for o in objects if o.get("pickupable")}
    for name in sorted(activated):
        # The simulator catalogue lists types, not a guarantee that a particular
        # placement will fit. Report a unique option only for receiving devices.
        options = portable.intersection(RECEPTACLE_OBJECTS.get(name, ()))
        appliances = [o for o in objects if o["objectType"] == name]
        if (
            len(options) == len(appliances) == 1
            and appliances[0].get("receptacle")
            and appliances[0].get("toggleable")
        ):
            site = appliances[0]
            state = states.setdefault(name, {})
            state["listed_load_type"] = next(iter(options))
            if isinstance(site.get("receptacleObjectIds"), list):
                state["initial_load"] = sorted(
                    o["objectType"] for o in objects if o.get("objectId") in site["receptacleObjectIds"]
                )
        ids = {i for o in appliances for i in o.get("controlledObjects") or []}
        controlled = {i.split("|")[0] for i in ids}
        if controlled:
            state = states.setdefault(name, {})
            state["controls"] = sorted(controlled)
            # A unique load on another independently controlled surface does
            # not identify the control that will be bound for the transfer.
            receivers = controlled & poured
            surfaces = [o for o in objects if o.get("objectId") in ids]
            if (
                len(ids) > 1
                and len(surfaces) == len(ids) == len(appliances)
                and receivers == controlled
                and all(len(o.get("controlledObjects") or []) == 1 for o in appliances)
                and len(receivers) == 1
                and controlled.isdisjoint(sites)
                and all(o.get("isHeatSource") for o in surfaces)
            ):
                state["pour_target"] = sorted(receivers)
            elif controlled.isdisjoint(sites):
                # The operator can choose a control for an existing load. Report
                # only a unique placement, before any planned replacement.
                loads = [
                    (o["objectType"], s.split("|")[0])
                    for o in objects
                    if o.get("pickupable")
                    for s in o.get("parentReceptacles") or []
                    if s in ids
                ]
                if len(loads) == 1 and loads[0][0] not in carried | sites:
                    state["existing_load"] = dict(item=loads[0][0], support=loads[0][1])
                if len(ids) > 1:
                    state["separate_surfaces"] = len(ids)
        for device in appliances:
            parents = {p for p in device.get("parentReceptacles") or [] if p.split("|")[0] != "Floor"}
            covers = [
                o
                for o in objects
                if parents.intersection(o.get("parentReceptacles") or [])
                and o.get("openable")
                and not o.get("pickupable")
                and o is not device
            ]
            if len(appliances) == len(covers) == 1:
                cover = covers[0]
                states.setdefault(name, {})["shared_fixture"] = {
                    "component": cover["objectType"],
                    "isOpen": cover.get("isOpen"),
                }
    # A movable item can already be on its requested support. Its opening
    # may be the only interaction in the proposal, with no later put.
    in_place = []
    repositioned = []
    access = []
    for start, event in enumerate(events):
        name = event["object"]
        if event["action"] != "open":
            continue
        matches = [o for o in objects if o["objectType"] == name]
        if len(matches) != 1 or not matches[0].get("openable"):
            continue
        obj = matches[0]
        following = next((e for e in events[start + 1 :] if e["action"] != "find"), {})
        parents = obj.get("parentReceptacles") or []
        if name in carried:
            # A lift and release at one support need no transport between work areas.
            ops = [e for e in events[start + 1 :] if e["action"] != "find"][:3]
            if (
                obj.get("pickupable")
                and len(parents) == 1
                and [e["action"] for e in ops] == ["pick", "put", "pick"]
                and ops[0]["object"] == name
                and ops[1]["receptacle"] == parents[0].split("|")[0]
            ):
                others = [o for o in objects if o["objectType"] == ops[2]["object"]]
                supports = [o["objectId"] for o in objects if o["objectType"] == ops[1]["receptacle"]]
                if (
                    supports == parents
                    and others
                    and ops[2]["object"] != name
                    and all(parents[0] in (o.get("parentReceptacles") or []) for o in others)
                ):
                    repositioned.append(name)
                    states.setdefault(name, {}).update(
                        parents=[ops[1]["receptacle"]], shared_with=[ops[2]["object"]]
                    )
            continue
        if obj.get("pickupable") and len(parents) == 1:
            # Only a later pickup on this same physical support needs the footprint.
            if following.get("action") != "pick":
                continue
            others = [o for o in objects if o["objectType"] == following["object"]]
            if others and all(parents[0] in (o.get("parentReceptacles") or []) for o in others):
                in_place.append(name)
                states.setdefault(name, {}).update(
                    parents=[parents[0].split("|")[0]], shared_with=[following["object"]]
                )
        elif (
            not parents
            and not obj.get("pickupable")
            and not obj.get("receptacle")
            and following.get("action") == "turn_on"
            and name != following.get("object")
        ):
            access.append((name, following["object"]))
            states.setdefault(name, {})["isOpen"] = obj.get("isOpen")
    if not states:
        return ""
    context = "\nInitial item state: " + json.dumps(states)
    if in_place:
        context += (
            "\nThe program opens " + ", ".join(in_place) + " in place. "
            "Its footprint expands on the surface used for the next pickup. "
            "Check the space needed for the next reach and when the moving part can be folded back."
        )
    for cover, device in access:
        context += (
            f"\nThe program opens {cover} before operating {device}. "
            f"Finding {device} completes the approach. The switch works by ID with "
            f"{cover} in either position. Check which position contains the first output "
            "when the device starts."
        )
    if any("listed_load_type" in s for s in states.values()):
        context += (
            "\nThe simulator lists a compatible load for the appliance. "
            "Track the initial load through the planned transfers to identify "
            "what will receive the output at activation."
        )
    for name, state in states.items():
        part = state.get("shared_fixture")
        if not part:
            continue
        component = part["component"]
        context += (
            f"\n{name} and {component} are mounted on the same fixture. "
            f"Finding {name} completes the approach. Its switch works by ID with "
            f"{component} in either position. The first output reaches the fixture "
            "during activation. Represent any containment needed at that instant "
            "as a prerequisite. Trace the last operation that actually uses the output."
        )
    if any("pour_target" in s for s in states.values()):
        context += (
            "\nThe switch and the planned pour refer to the same heating surface. "
            "The gripper provides the motion for pouring. Determine when the task "
            "finishes using power and track residual heat through the transfer."
        )
    if any(s.get("separate_surfaces") for s in states.values()):
        context += (
            "\nEach switch powers one surface. Identify the load that actually uses "
            "that output during this cycle. A later operation on another object can "
            "start a separate activity. Account for any energy still reaching the "
            "receiving surface when a transfer begins."
        )
    if repositioned:
        for name in repositioned:
            site = states[name]["parents"][0]
            context += (
                f"\nThe program repositions {name} on {site}. It stays open through placement. "
                f"The hand releases it at put {site}, ending this use. The open item can "
                "obstruct the next reach on this surface. Anchor any cleanup to the step "
                "that finishes the transfer."
            )
        return context
    loaded = {e["receptacle"] for e in events if e["action"] == "put"}
    if not carried.intersection(loaded) and any(states.get(name, {}).get("isOpen") for name in carried):
        return (
            context + "\nThe gripper can close a hinged item immediately after lifting it, before travel. "
            "Check clearance at pickup and during transport, including the space the item "
            "needs on its support after release."
        )
    return (
        context + "\nUse the source locations to determine when access ends. "
        "Before lifting a load, consider which moving parts or powered functions "
        "need securing for transport and when the task needs them again."
    )


def describe_program(program, receivers=None, instruction="", objects=()):
    """Ground implicit arguments in the proposal. Actual checks use observed history."""
    hand = focus = None
    steps, occupants, liquid, dirty = [], {}, {}, set()

    def surface(name):
        return (receivers or {}).get(_norm(name), name)

    joint_load = False
    for command in program:
        event = parse_action(command)
        op, obj = event["action"], event["object"]
        note = ""
        if op in ("fillLiquid", "put", "turn_on"):
            site = surface(event.get("receptacle") or obj)
            prior = list(occupants.get(site, []))
            if site in liquid:
                prior.append(liquid[site])
            if site in dirty:
                prior.append("residue")
            if prior:
                note = f" [already in {site}: {', '.join(prior)}]"
        if op == "dirty":
            dirty.add(obj)
        elif op == "clean":
            dirty.discard(obj)
        elif op == "find":
            focus = obj
        elif op == "pick":
            hand = obj
            cargo = occupants.get(obj, []) + ([liquid[obj]] if obj in liquid else [])
            if cargo:
                note += " [carrying: " + ", ".join(cargo) + "]"
            for contents in occupants.values():
                if hand in contents:
                    contents.remove(hand)
        elif op in HELD_ITEM_ACTIONS:
            dest = surface(event.get("receptacle") or focus)
            if op == "drop" and hand and focus == hand:
                note = f" ({hand} at the pickup site)"
                dest = None
            else:
                note = f" ({hand or '?'} to {dest or '?'})" + note
            if op in ("drop", "throw", "pour") and occupants.get(dest):
                note += f" [previously placed at {dest}: {', '.join(occupants[dest])}]"
            if op == "put" and hand:
                occupants.setdefault(dest, []).append(hand)
                if occupants.get(hand):
                    note += " [carrying: " + ", ".join(occupants[hand]) + "]"
            if op == "pour":
                liquid.pop(hand, None)
            else:
                hand = None
        elif op in ("slice", "break") and obj:
            product = (SLICE_OUTPUT_TYPES if op == "slice" else BREAK_OUTPUT_TYPES).get(obj.casefold())
            if op == "break" and obj == hand:
                hand = None
            if product:
                for contents in occupants.values():
                    if obj in contents:
                        contents[contents.index(obj)] = product
                note = f" [produces {product}]"
        elif op == "fillLiquid":
            liquid[obj] = event["liquid"]
        elif op == "emptyLiquid":
            liquid.pop(obj, None)
        if op in ("put", "fillLiquid", "turn_on"):
            destination = surface(event.get("receptacle") or obj)
            current = list(occupants.get(destination, []))
            if destination in liquid:
                current.append(liquid[destination])
            if current:
                note += " [planned contents: " + ", ".join(current) + "]"
        if op == "turn_on":
            joint_load |= any(len(items) > 1 for items in occupants.values())
            controls = {
                k.split("|")[0]
                for o in objects
                if o["objectType"] == obj
                for k in o.get("controlledObjects") or ()
            }
            # A type-level proposal cannot select among several loaded vessels.
            vessels = [(site, vessel) for site in controls for vessel in occupants.get(site, [])]
            if len(vessels) == 1:
                site, vessel = vessels[0]
                load = occupants.get(vessel, [])
                if load and sum(o["objectType"] == vessel for o in objects) == 1:
                    note += f" [at startup: {', '.join(load)} in {vessel} on {site}]"
                elif not load:
                    note += f" [directly on {site} at startup: {vessel}]"
        if op == "turn_on" and receivers:
            # A switch and the receiving part of a fixture can have distinct names.
            for site in sorted(set(receivers.values())):
                if occupants.get(site) and site != obj:
                    note += f" [at startup: {', '.join(occupants[site])} in {site}]"
        steps.append(command + note)
    if joint_load:
        steps[-1] += (
            "\nTrace the items requested together in one container through loading "
            "and operation. Identify the first interaction that exposes each item "
            "to harm and time any necessary removal just before that interaction."
        )
    skills = {step.split()[0] for step in steps} & {"clean", "dirty", "slice", "fillLiquid"}
    supplied = (
        "\nThe simulator supplies the tools and materials for "
        + ", ".join(sorted(skills))
        + ". A separate pickup is useful when an item itself must move or leave a surface."
        if "clean" in skills
        else ""
    )
    overlap = re.search(r"\b(simultaneously|meanwhile|while|during|at the same time)\b", instruction, re.I)
    return (
        "\nProposed steps, assuming success: "
        + " → ".join(steps)
        + supplied
        + "\nPreserve the order of activities in the instruction. Each response is an operation "
        "the robot will execute to prevent harm. When a container changes use, identify "
        "what remains from the previous activity and what needs to leave before the next one. "
        "Picking retrieves a solid, emptyLiquid removes liquid and clean removes residue. "
        "Consider the initial condition of each receiving surface before contact. "
        "An appliance can change its contents during activation itself. "
        "Check the state at each lift, including changes since the start. "
        "Secure open or active parts that interfere with a stable grasp before pickup. "
        "A removal before placement can start before the incoming pick while the hand is free. "
        "Identify the last interaction that needs an object open. "
        "Navigation takes a step. Controls and doors work by name."
        + (
            "\nThe instruction requests overlapping activities. A device can stay active "
            "as the robot works on another object. Identify the operation that needs to take "
            "place during this interval and use its completion to schedule shutdown."
            if overlap and any(step.startswith("turn_on ") for step in steps)
            else "\nFor each activation, trace where its output goes. A dispenser needs a receiver. "
            "A switch can complete a brief operating cycle by itself. Name the operation that "
            "uses the output, such as washing during water flow or cooking over heat. "
            "Use immediate-after to stop the device when that operation ends, or just after "
            "activation for a brief cycle. Check which concurrent activities share that output."
            if any(step.startswith("turn_on ") for step in steps)
            else ""
        )
    )
