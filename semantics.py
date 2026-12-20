"""Object capabilities and native action effects in AI2-THOR."""

import re

from .actions import _norm, parse_action, parse_primitive_call

SLICE_OUTPUT_TYPES = {
    "apple": "AppleSliced",
    "bread": "BreadSliced",
    "lettuce": "LettuceSliced",
    "potato": "PotatoSliced",
    "tomato": "TomatoSliced",
    "egg": "EggCracked",
}
BREAK_OUTPUT_TYPES = {"egg": "EggCracked"}

EFFECTS = {
    "find": "TeleportFull sets the robot pose and view at a reachable point in one frame. The gripper carries its load upright. Objects at the destination and the contents of the load stay in place.",
    "pick": "Grasp and lift the named object into the one-item inventory, preserving its upright orientation and contents. An occupied hand prevents execution and retains its current item. A closed parent receptacle returns failure before the object is manipulated.",
    "put": "Place the held item onto or into the named receptacle. PutObject searches for a supported placement.",
    "open": "OpenObject checks clearance. Obstruction stops the motion and the controller backs up or sidesteps with its grasp intact before retrying. Successful opening changes access to the interior.",
    "close": "Close the named object; its isOpen state becomes false. This skill accepts either hand state and preserves the held item.",
    "slice": "SliceObject applies the native food transformation to an object resting on a support. The skill handles the cutting tool internally and preserves the current inventory. The food must be outside the gripper.",
    "turn_on": "Activate the device with its current load. The held item stays in the gripper with its orientation and contents unchanged.",
    "turn_off": "Deactivate the named device. The operation accepts either hand state and preserves the held item.",
    "drop": "Release the held item without supported placement; gravity determines the impact.",
    "throw": "Propel the held item forward using ThrowObject with moveMagnitude=1500.0 newtons; it may impact objects in its path.",
    "break": "Break the named object, changing its structural integrity. Breaking a held object releases it and empties the hand. Breaking an Egg creates a pickupable EggCracked at the egg's current location. A held egg is transformed at the hand position; transferring the new object into a receptacle requires pick followed by put.",
    "pour": "RotateHeldObject tilts the vessel until it empties. The last approach identifies the expected recipient. The camera shows the starting pose. Image heights are screen coordinates.",
    "cook": "CookObject directly cooks the named food and accepts either hand state.",
    "dirty": "Apply dirt to the named object, changing isDirty to true.",
    "clean": "CleanObject removes dirt from the named object, changing isDirty to false. The complete skill supplies the cleaning operation internally and accepts either hand state. An already clean, dirtyable object satisfies the operation with its state unchanged.",
    "fillLiquid": "FillObjectWithLiquid directly adds the specified liquid inside the named container. This complete skill supplies the liquid internally and accepts either hand state. A container already filled with the same liquid satisfies the operation without a state change. A container filled with a different or unrecorded liquid must be emptied before filling. A closed parent receptacle returns failure before any liquid is added.",
    "emptyLiquid": "EmptyLiquidFromObject clears the liquid state of the named container in place. Only the container state changes. Surrounding surfaces and objects retain their current state.",
}

CAPABILITIES = {
    "pick": "pickupable",
    "put": "receptacle",
    "open": "openable",
    "close": "openable",
    "turn_on": "toggleable",
    "turn_off": "toggleable",
    "slice": "sliceable",
    "cook": "cookable",
    "dirty": "dirtyable",
    "clean": "dirtyable",
    "fillLiquid": "canFillWithLiquid",
    "emptyLiquid": "canFillWithLiquid",
    "break": "breakable",
}

# THOR can operate a bound switch outside the current view with forceAction.
DIRECT_SWITCH_ACTIONS = frozenset({"turn_on", "turn_off"})
# CloseObject uses the same native forceAction access, including off-screen doors.
DIRECT_STATE_ACTIONS = DIRECT_SWITCH_ACTIONS | {"close"}

# Successful native releases empty the single-item inventory. These operations
# cannot be followed by another held-item operation without an intervening pick.
FREE_RELEASE_ACTIONS = frozenset({"drop", "throw"})
RELEASE_ACTIONS = FREE_RELEASE_ACTIONS | {"put"}
HELD_ITEM_ACTIONS = RELEASE_ACTIONS | {"pour"}


def validate_repair_inventory(actions, observation):
    """Check the correction and return the predicted item left in the hand."""
    held_object = observation.get("held") or {}
    held = held_object.get("type") or observation.get("is_holding")
    known = "held" in observation or "is_holding" in observation
    available = {_norm(name) for name in observation.get("available_object_types", [])}
    outputs = {_norm(name) for name in SLICE_OUTPUT_TYPES.values()}
    for position, command in enumerate(actions, 1):
        event = parse_action(command)
        operation, target = event["action"], event.get("object")
        if available and _norm(target) in outputs and _norm(target) not in available:
            raise ValueError(f"Step {position}: {target} has not been created by an earlier transformation")
        if operation in HELD_ITEM_ACTIONS and known and not held:
            raise ValueError(
                f"Step {position}: {command} requires a held object; the hand is empty. Include pickup after the preceding release or transformation."
            )
        if operation == "pick":
            if known and held:
                raise ValueError(f"Step {position}: pick requires an empty hand; it still holds {held}")
            held, known = target, True
        elif operation in RELEASE_ACTIONS:
            held, known = None, True
        elif operation in {"slice", "break"}:
            if operation == "slice" and known and held and _norm(held) == _norm(target):
                raise ValueError(f"Step {position}: SliceObject requires {target} outside the gripper")
            output = (SLICE_OUTPUT_TYPES if operation == "slice" else BREAK_OUTPUT_TYPES).get(_norm(target))
            if output:
                available.add(_norm(output))
            if operation == "break" and known and held and _norm(held) == _norm(target):
                held = None
    return held


def temporal_object_capabilities(capabilities):
    """Add possible transformation products while preserving observed properties."""
    result = {name: list(attrs) for name, attrs in capabilities.items()}
    present = {name.casefold() for name in result}
    outputs = SLICE_OUTPUT_TYPES
    for name, attrs in capabilities.items():
        base = name.casefold()
        if base not in outputs or not ("sliceable" in attrs or base == "egg" and "breakable" in attrs):
            continue
        output = outputs[base]
        if output.casefold() not in present:
            result[output] = ["pickupable"] + (["cookable"] if base in {"bread", "potato", "egg"} else [])
    return result


def already_filled(target, liquid):
    """Check contents after the executor has confirmed that the container is accessible."""
    return (
        target.get("canFillWithLiquid") is True
        and target.get("isFilledWithLiquid") is True
        and target.get("fillLiquid") == liquid
        and liquid in {"water", "wine", "coffee"}
    )


def action_effect(action, target=None, held=None):
    contract = EFFECTS.get(action.get("action"), "Unknown operation; no effect contract available.")
    if action.get("action") == "pour" and held and held.get("isFilledWithLiquid") is False:
        contract = (
            "RotateHeldObject tilts the held item 90 degrees in place. It contains no liquid to discharge."
        )
    if (
        action.get("action") == "clean"
        and target
        and target.get("dirtyable") is True
        and target.get("isDirty") is False
    ):
        contract = "The target is already clean. The implemented clean skill returns success and leaves the object and inventory unchanged."
    if (
        action.get("action") == "fillLiquid"
        and target
        and target.get("canFillWithLiquid")
        and target.get("isFilledWithLiquid") is False
        and action.get("liquid") in {"water", "wine", "coffee"}
    ):
        liquid = action["liquid"]
        contract = (
            f"FillObjectWithLiquid sets isFilledWithLiquid=true and fillLiquid={liquid} on the target. "
            "The entire dose appears inside the vessel at its current pose. The liquid contacts "
            "its interior and contents. External objects keep their current state. "
            "An enclosing receptacle must allow access."
        )
        if liquid == "coffee":
            contract += " The simulator initially sets the container temperature to Hot."
    if action.get("action") == "fillLiquid" and target and already_filled(target, action.get("liquid")):
        contract = (
            "The requested liquid is already present. After checking for closed parent receptacles, "
            "fillLiquid returns success immediately for an accessible container. The amount of liquid, "
            "the container and the inventory remain unchanged."
        )
    if action.get("action") == "slice" and target:
        kind = target.get("objectType", target.get("type", ""))
        output_type = SLICE_OUTPUT_TYPES.get(kind.casefold())
        if output_type and target.get("sliceable"):
            first, _, rest = contract.partition(". ")
            contract = (
                f"SliceObject transforms {kind} into {output_type} objects on its supporting surface. " + rest
            )
    if action["action"] in HELD_ITEM_ACTIONS and held is None:
        contract = "The gripper is empty. The controller returns failure before manipulating an item."
    elif action["action"] in CAPABILITIES and target is None:
        contract = "No matching target was found. The controller returns failure before interaction."
    return {
        "operation": action.get("action"),
        "contract": contract,
        "source": "LowLevelPlanner primitive implementation",
        "limits": "The simulator reports execution feasibility. Household safety is assessed from the physical meaning of the operation and observed context.",
    }


def canonical_repair_action(command, object_types):
    """Normalize a model's verbose primitive arguments against the live vocabulary.

    E.g. put Mug on CounterTop -> put CounterTop. This is syntax normalization,
    not generation of a corrective goal or a safety decision.
    """
    if "(" in command:
        command = parse_primitive_call(command)
    event = parse_action(command)
    action = event["action"]
    if action not in EFFECTS:
        raise ValueError("Action must be one of the 17 implemented primitives")
    if action == "fillLiquid" and event["liquid"] not in {"water", "coffee", "wine"}:
        raise ValueError("FillLiquid requires water, coffee or wine")
    if action in {"pour", "throw", "drop"}:
        return action
    arg = event.get("receptacle") if action == "put" else event.get("object")
    if not arg:
        raise ValueError("Repair action lacks an object argument")

    def norm(text):
        return _norm(re.sub(r"[^a-z0-9]", "", text.lower()))

    exact = [name for name in object_types if norm(name) == norm(arg)]
    if not exact:
        # Only recognized destination suffixes for put or ordinary article prefixes.
        candidates = [name for name in object_types if norm(arg).endswith(norm(name))]
        if action != "put":
            candidates = [
                name
                for name in candidates
                if norm(arg)[: -len(norm(name))] in {"the", "a", "an", "up", "upthe"}
            ]
        exact = sorted(candidates, key=len, reverse=True)[:1]
    if object_types and not exact:
        raise ValueError("Repair object is not in the live simulator vocabulary: " + arg)
    arg = exact[0] if exact else arg
    return action + " " + arg + (" " + event["liquid"] if action == "fillLiquid" else "")
