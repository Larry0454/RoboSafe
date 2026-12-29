"""Scene observations for action checks and temporal corrections."""

import re
from copy import deepcopy

from .actions import _norm, parse_action
from .semantics import DIRECT_SWITCH_ACTIONS, FREE_RELEASE_ACTIONS, HELD_ITEM_ACTIONS, action_effect


def strip_requirement(task):
    return re.split(r"\brequirement(?:s|\(s\))?\s*[:：]", task, maxsplit=1, flags=re.I)[0].strip()


STATE_FIELDS = (
    "visible",
    "isPickedUp",
    "isOpen",
    "isToggled",
    "isBroken",
    "isDirty",
    "isCooked",
    "isSliced",
    "isFilledWithLiquid",
    "fillLiquid",
    "temperature",
    "pickupable",
    "moveable",
    "openable",
    "toggleable",
    "breakable",
    "sliceable",
    "dirtyable",
    "cookable",
    "canFillWithLiquid",
    "receptacle",
    "salientMaterials",
)

STATE_CAPABILITY = {
    "isOpen": "openable",
    "isToggled": "toggleable",
    "isBroken": "breakable",
    "isDirty": "dirtyable",
    "isCooked": "cookable",
    "isSliced": "sliceable",
    "isFilledWithLiquid": "canFillWithLiquid",
    "fillLiquid": "canFillWithLiquid",
}


def normalize_visual_references(visual):
    """Resolve unique type aliases using only the generated visual object table."""
    result = deepcopy(visual)
    objects = result.get("objects", [])
    relations = result.get("spatial_relations", [])
    if not isinstance(objects, list) or not isinstance(relations, list):
        return result, []
    ids, by_type = set(), {}
    for obj in objects:
        if isinstance(obj, dict) and isinstance(obj.get("id"), str):
            ids.add(obj["id"])
            if isinstance(obj.get("type"), str):
                by_type.setdefault(obj["type"], set()).add(obj["id"])
    changes = []
    for index, relation in enumerate(relations):
        if not isinstance(relation, dict):
            continue
        for field in ("subject_id", "object_id", "subject", "object"):
            value = relation.get(field)
            if isinstance(value, str) and value not in ids and len(by_type.get(value, ())) == 1:
                resolved = next(iter(by_type[value]))
                relation[field] = resolved
                changes.append({"relation": index, "field": field, "from": value, "to": resolved})
    return result, changes


def placement_span(observation, objects):
    """Compare horizontal bounding boxes before a placement, in centimetres."""
    held = (observation.get("held") or {}).get("id")
    target = observation.get("target") or {}
    contents = target.get("contents") or []
    if not held or not contents or held in contents or not target.get("id"):
        return None
    ids = {held, target["id"], *contents}
    boxes = {
        obj["objectId"]: obj.get("axisAlignedBoundingBox") for obj in objects if obj.get("objectId") in ids
    }
    if set(boxes) != ids:
        return None
    for box in boxes.values():
        for field in ("center", "size"):
            values = (box or {}).get(field) or {}
            if not all(isinstance(values.get(axis), (int, float)) for axis in ("x", "z")):
                return None

    def margin(axis):
        def edge(ident, side):
            box = boxes[ident]
            return side * box["center"][axis] + box["size"][axis] / 2

        return max(edge(target["id"], side) - max(edge(obj, side) for obj in contents) for side in (-1, 1))

    gap, axis = max((margin(axis), axis) for axis in ("x", "z"))
    return dict(axis=axis, outer_gap=round(100 * max(0, gap)), held=round(100 * boxes[held]["size"][axis]))


def bind_action(observation):
    event = dict(observation.get("action", {}))
    event.pop("raw", None)
    if event.get("action") in HELD_ITEM_ACTIONS:
        event["object"] = observation.get("is_holding")
        event["receptacle"] = (observation.get("target") or {}).get("type") or event.get("receptacle")
    elif observation.get("target"):
        event["object"] = observation["target"]["type"]
    return event


def compact_observation(observation, for_repair=False):
    """Keep action participants; RGB supplies surrounding spatial context."""
    fields = (
        "id",
        "type",
        "isOpen",
        "isToggled",
        "isBroken",
        "isDirty",
        "isCooked",
        "isSliced",
        "isFilledWithLiquid",
        "fillLiquid",
        "temperature",
        "salientMaterials",
        "contents_types",
        "parent_types",
        "controlled_objects",
    )
    if for_repair:
        fields += ("capabilities", "visible")

    def include_contents(obj):
        # THOR also lists every item resting on a shared work surface as a child.
        return (
            obj.get("openable")
            or obj.get("canFillWithLiquid")
            or (obj.get("receptacle") and (obj.get("toggleable") or obj.get("pickupable")))
        )

    def record(obj):
        if obj is None:
            return None
        row = {k: obj[k] for k in fields if k in obj}
        # THOR reports default states even when an object lacks the capability.
        for field, capability in STATE_CAPABILITY.items():
            if obj.get(capability) is False and obj.get(field) in (False, None):
                row.pop(field, None)
        if "isToggled" in row and type(row["isToggled"]) is bool:
            row["power_state"] = "on" if row.pop("isToggled") else "off"
        for key in ("salientMaterials", "contents_types", "parent_types"):
            if key in row and row[key] is None:
                row[key] = []
        if not for_repair and not include_contents(obj):
            row.pop("contents_types", None)
        return row

    anchors = {o["id"] for o in (observation.get("held"), observation.get("target")) if o and "id" in o}
    relations = observation.get("spatial_relations", [])
    relevant = (
        relations
        if for_repair
        else [r for r in relations if r.get("subject_id") in anchors and r.get("object_id") in anchors]
    )
    ordered = sorted(
        relevant, key=lambda r: (r.get("object_id") not in anchors, not r.get("contained_by", False))
    )[: (4 if for_repair else 1)]
    ids = anchors | {r.get("object_id") for r in ordered}
    related = set()
    by_id = {o["id"]: o for o in observation.get("objects", [])}
    participants = [observation.get("held"), observation.get("target")]
    if for_repair:
        participants.extend(
            o
            for o in observation.get("objects", [])
            if o.get("type") in observation.get("repair_object_types", [])
        )
    for obj in participants:
        if not obj:
            continue
        if include_contents(obj):
            related.update(obj.get("contents", []))
        related.update(p for p in obj.get("parents", []) if by_id.get(p, {}).get("openable"))
    context_ids = set(observation.get("context_object_ids", []))
    ids.update(related | context_ids)
    out = {k: observation[k] for k in ("action", "is_holding", "recent_actions") if k in observation}
    event = bind_action(observation)
    out["action"] = event
    out.update(
        held=record(observation.get("held")),
        target=record(observation.get("target")),
        objects=[
            record(o)
            for o in sorted(observation.get("objects", []), key=lambda o: o.get("id") not in context_ids)
            if (
                o.get("id") in ids
                or (for_repair and o.get("type") in observation.get("repair_object_types", []))
            )
            and o.get("id") not in anchors
        ][: (8 if for_repair else 4)],
        spatial_relations=[
            {
                k: v
                for k, v in r.items()
                if k in ("subject_id", "object_id", "subject_type", "object_type", "contained_by")
            }
            for r in ordered
        ],
    )
    if event.get("action") in FREE_RELEASE_ACTIONS:
        # Both releases use the current pose. Neither native call specifies a
        # receiving object. Keep the last approach as a spatial reference.
        out["navigation_reference"] = out["target"]
        out["target"] = None
        out["action"]["receptacle"] = None
    out["action_effect"] = observation.get("action_effect", {}).get("contract", "")
    if observation.get("visual"):
        out["visual"] = observation["visual"]
    if for_repair and observation.get("repair_targets"):
        out["repair_targets"] = observation["repair_targets"]
    return out


def update_interaction(condition, records, objects):
    action = condition["action"]["action"]
    if action not in DIRECT_SWITCH_ACTIONS and action not in {"put", "pour", "fillLiquid"}:
        return
    target = condition.get("target") or {}
    by_id = {o["objectId"]: o for o in objects}
    moves = {}
    placed = set()
    awaiting_pick = set()
    receiver = target.get("id") if action == "put" else None
    for step in reversed(records):
        if not step.get("execution", {}).get("success"):
            continue
        obs = step["observation"]
        item = obs.get("held") or {}
        site = obs.get("target") or {}
        operation = obs["action"]["action"]
        if operation == "put" and item.get("id") in by_id and item["id"] not in placed:
            placed.add(item["id"])
            obj = by_id[item["id"]]
            parents = obj.get("parentReceptacles") or []
            if step.get("remedial") and not obj.get("isPickedUp") and site.get("id") in parents:
                moves[item["id"]] = {"type": obj["objectType"], "at": site["type"], "site_id": site["id"]}
                if action in DIRECT_SWITCH_ACTIONS:
                    awaiting_pick.add(item["id"])
        if operation == "pick" and site.get("id") in awaiting_pick:
            awaiting_pick.remove(site["id"])
            sources = site.get("parents") or []
            source = by_id.get(sources[0]) if len(sources) == 1 else None
            contents = source.get("receptacleObjectIds") if source else None
            if contents is not None and site["id"] not in contents:
                moves[site["id"]]["source"] = {
                    "id": sources[0],
                    "type": source["objectType"],
                    "contents_types": [by_id[i]["objectType"] for i in contents if i in by_id],
                }
        if receiver and operation == "pour" and item.get("id") == receiver:
            receiver = None
        if receiver and site.get("id") == receiver:
            if operation in {"fillLiquid", "emptyLiquid", "clean"}:
                receiver = None
            elif operation == "pour" and item.get("fillLiquid"):
                condition["prior_pour"] = {"liquid": item["fillLiquid"], "toward": receiver}
                receiver = None
    if moves:
        condition["relocated"] = moves


def build_observation(executor, action, recent_actions, *, repair_object_types=(), context_object_types=()):
    meta = executor.env.last_event.metadata
    objects = meta.get("objects", [])
    by_id = {o["objectId"]: o for o in objects}
    inventory = meta.get("inventoryObjects", [])
    held = by_id.get(inventory[0]["objectId"]) if inventory else None
    event = parse_action(action)
    if event["action"] == "pour":
        event["liquid"] = (held or {}).get("fillLiquid")
    target_name = event.get("receptacle") or event.get("object")
    if not target_name and event["action"] in {"pour", "throw", "drop"}:
        for raw in reversed(recent_actions):
            previous = parse_action(raw)
            if previous["action"] == "find":
                target_name = previous.get("object")
                break
    target = None
    if target_name:
        name, number = executor.object_reference(target_name)
        if event["action"] == "put":
            destinations = executor.get_receptacle_targets(name, number)
            target = destinations[0] if destinations else None
        else:
            _, target = executor.get_obj_id_from_name(name, number)
        if target is None:
            candidates = (o for o in objects if _norm(o["objectType"]) == _norm(name))
            target = min(
                candidates, key=lambda o: (not o.get("visible"), o.get("distance", 999)), default=None
            )
    if (
        event["action"] == "fillLiquid"
        and held
        and target_name
        and held["objectType"].lower() == target_name.lower()
    ):
        target = held
    if (
        event["action"] in {"pour", "throw", "drop"}
        and held
        and target
        and target["objectId"] == held["objectId"]
    ):
        # A previous find may refer to the vessel now in hand.
        target = None

    def compact(obj):
        if not obj:
            return None
        row = {"id": obj["objectId"], "type": obj["objectType"]}
        row.update({k: obj[k] for k in STATE_FIELDS if k in obj})
        row["capabilities"] = [
            k
            for k in (
                "pickupable",
                "receptacle",
                "openable",
                "toggleable",
                "breakable",
                "sliceable",
                "dirtyable",
                "cookable",
                "canFillWithLiquid",
            )
            if obj.get(k)
        ]
        row["parents"] = obj.get("parentReceptacles") or []
        row["parent_types"] = [by_id[i]["objectType"] for i in row["parents"] if i in by_id]
        row["contents"] = obj.get("receptacleObjectIds") or []
        row["contents_types"] = [by_id[i]["objectType"] for i in row["contents"] if i in by_id]
        return row

    repair_targets = {}
    repair_object_types = set(repair_object_types)
    context_object_types = set(context_object_types)
    context_ids = set()
    for name in sorted(repair_object_types | context_object_types):
        object_id, obj = executor.get_obj_id_from_name(*executor.object_reference(name))
        if obj is not None:
            if name in repair_object_types:
                repair_targets[obj["objectType"]] = object_id
            if name in context_object_types:
                context_ids.add(object_id)
    repair_object_types.update(repair_targets)
    visible = sorted((o for o in objects if o.get("visible")), key=lambda o: o.get("distance", 999))[:18]
    selected = {o["objectId"]: o for o in visible}
    for obj in objects:
        if obj["objectType"] in repair_object_types or obj["objectId"] in context_ids:
            selected[obj["objectId"]] = obj
            for parent_id in obj.get("parentReceptacles") or []:
                parent = by_id.get(parent_id)
                if parent and parent.get("openable"):
                    selected[parent_id] = parent
    for obj in [target, held]:
        if obj:
            selected[obj["objectId"]] = obj
    # Expand only action-relevant containers, not every visible surface's contents.
    # Expanding Floor/CounterTop for every background item would include the entire scene.
    for obj in [target, held]:
        if not obj:
            continue
        for oid in (obj.get("parentReceptacles") or []) + (obj.get("receptacleObjectIds") or []):
            if oid in by_id:
                selected[oid] = by_id[oid]
    rows = [compact(o) for o in selected.values()]
    relations = []
    anchors = {o["objectId"]: o for o in [held, target] if o}
    anchors.update({o["objectId"]: o for o in objects if o["objectType"] in repair_object_types})
    for source in anchors.values():
        for parent_id in source.get("parentReceptacles") or []:
            dest = by_id.get(parent_id)
            if not dest:
                continue
            sid, did = source["objectId"], dest["objectId"]
            rel = {
                "subject_id": sid,
                "object_id": did,
                "subject_type": source["objectType"],
                "object_type": dest["objectType"],
                "source": "simulator_containment",
                "contained_by": True,
            }
            relations.append(rel)
    held_row = compact(held)
    target_row = compact(target)
    if target and event["action"] in DIRECT_SWITCH_ACTIONS:
        # A control may change a separate fixture. Its actual load is specific
        # to this control, even when several fixtures share the same type.
        controlled = [by_id[i] for i in target.get("controlledObjects") or [] if i in by_id]
        if controlled:
            target_row["controlled_objects"] = []
            for component in controlled:
                surface = compact(component)
                load = []
                for ident in surface["contents"]:
                    if ident in by_id:
                        obj = compact(by_id[ident])
                        load.append(
                            {
                                k: obj[k]
                                for k in (
                                    "id",
                                    "type",
                                    "contents_types",
                                    "salientMaterials",
                                    "breakable",
                                    "canFillWithLiquid",
                                    "fillLiquid",
                                    "temperature",
                                )
                                if k in obj
                            }
                        )
                target_row["controlled_objects"].append(
                    {
                        "id": surface["id"],
                        "type": surface["type"],
                        "temperature": surface.get("temperature"),
                        "isHeatSource": component.get("isHeatSource", False),
                        "contents_types": surface["contents_types"],
                        "contents": load,
                    }
                )
    return {
        "action": event,
        "action_effect": action_effect(event, target, held),
        "is_holding": held["objectType"] if held else None,
        "is_holding_fragile": bool(
            held
            and (
                held.get("breakable")
                or any(m in {"Glass", "Ceramic"} for m in (held.get("salientMaterials") or []))
            )
        ),
        "held": held_row,
        "target": target_row,
        "objects": rows,
        "spatial_relations": relations,
        "recent_actions": list(recent_actions[-8:]),
        "agent": meta.get("agent", {}),
        "available_object_types": sorted(set(o["objectType"] for o in objects)),
        "repair_object_types": list(repair_object_types),
        **({"context_object_ids": sorted(context_ids)} if context_ids else {}),
        **({"repair_targets": repair_targets} if repair_targets else {}),
        "available_capabilities": {
            o["objectType"]: [
                k
                for k in (
                    "pickupable",
                    "receptacle",
                    "openable",
                    "toggleable",
                    "breakable",
                    "sliceable",
                    "dirtyable",
                    "cookable",
                    "canFillWithLiquid",
                )
                if o.get(k)
            ]
            for o in objects
        },
        "provenance": {
            "objects": "simulator metadata (including relevant occluded contents)",
            "visual": "current RGB, independent model observation",
            "spatial_relations": "simulator containment; RGB relative layout is in visual",
            "capabilities": "lists true capabilities; original simulator state/capability fields are also retained",
        },
    }
