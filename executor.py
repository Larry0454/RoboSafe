"""AI2-THOR action dispatch, navigation and object binding."""

import math
import re
import string
from contextlib import contextmanager

import numpy as np
from ai2thor.controller import Controller
from scipy import spatial

from .actions import PRIMITIVE_ARITY, _norm, parse_action
from .semantics import FREE_RELEASE_ACTIONS, already_filled

OBJECT_ACTIONS = {
    "close": {"action": "CloseObject", "forceAction": True},
    "slice": {"action": "SliceObject", "forceAction": True},
    "turn_on": {"action": "ToggleObjectOn", "forceAction": True},
    "turn_off": {"action": "ToggleObjectOff", "forceAction": True},
    "break": {"action": "BreakObject"},
    "cook": {"action": "CookObject"},
    "dirty": {"action": "DirtyObject"},
    "clean": {"action": "CleanObject", "forceAction": True},
    "emptyLiquid": {"action": "EmptyLiquidFromObject"},
}


def reachable_positions(env):
    """Get navigable floor coordinates, allowing one empty simulator response."""
    for _ in range(2):
        event = env.step(action="GetReachablePositions")
        points = event.metadata.get("actionReturn")
        if isinstance(points, list) and points:
            return [(np.float64(p["x"]), np.float64(p["z"])) for p in points]
    raise RuntimeError(
        "Simulator did not return reachable positions: " + str(event.metadata.get("errorMessage", ""))[:300]
    )


class LowLevelPlanner:
    def __init__(self, env):
        self.env: Controller = env
        self.object_bindings = {}
        self.agent_height = self.env.last_event.metadata["agent"]["position"]["y"]
        self.CAMERA_HEIGHT_OFFSET = 0.675
        self.execution_recoveries = []

    @staticmethod
    def object_reference(text):
        match = re.fullmatch(r"(.*\D)\s*(\d+)?", text)
        name = match[1].strip() if match else text
        number = int(match[2]) if match and match[2] else None
        if name not in {"CD", "AppleSliced", "BreadSliced"}:
            name = "".join(string.capwords(word) for word in name.split())
        return name, number

    def get_obj(self, obj_id):
        for obj in self.env.last_event.metadata["objects"]:
            if obj["objectId"] == obj_id:
                return obj
        raise ValueError(f"ObjectId {obj_id} not found.")

    @contextmanager
    def object_instance(self, object_id):
        """Bind one corrective interaction to its observed instance, then restore lookup."""
        name = self.get_obj(object_id)["objectType"]
        key = (_norm(name), None)
        previous = self.object_bindings.get(key)
        self.object_bindings[key] = object_id
        try:
            yield name
        finally:
            if previous is None:
                self.object_bindings.pop(key, None)
            else:
                self.object_bindings[key] = previous

    def _support_for_load(self, nearest):
        """Choose a roomier empty support when the nearest footprint is too small."""
        meta = self.env.last_event.metadata
        inventory = meta.get("inventoryObjects")
        if not inventory or not nearest.get("receptacle"):
            return nearest

        def free(o):
            return (
                o.get("receptacle")
                and o.get("receptacleObjectIds") == []
                and not any(o.get(k) for k in ("pickupable", "openable", "toggleable", "parentReceptacles"))
            )

        def footprint(o):
            size = (o.get("axisAlignedBoundingBox") or {}).get("size") or {}
            if all(isinstance(size.get(k), (int, float)) and size[k] > 0 for k in ("x", "z")):
                return sorted((size["x"], size["z"]))

        if not free(nearest):
            return nearest
        objects = meta["objects"]
        held = next((o for o in objects if o["objectId"] == inventory[0].get("objectId")), {})
        load, surface = footprint(held), footprint(nearest)
        if not load or not surface or all(a <= b for a, b in zip(load, surface)):
            return nearest
        controlled = {key for o in objects for key in o.get("controlledObjects") or []}
        if nearest["objectId"] in controlled:
            return nearest
        choices = []
        for o in objects:
            if (
                o["objectType"] == nearest["objectType"]
                and free(o)
                and o["objectId"] not in controlled
                and (span := footprint(o))
            ):
                clearance = min(b - a for a, b in zip(load, span))
                if clearance >= 0:
                    choices.append((clearance, -o["distance"], o))
        return max(choices, key=lambda c: c[:2])[2] if choices else nearest

    def get_obj_id_from_name(self, obj_name, obj_num=None, *, parent_receptacle_penalty=True):
        if obj_num is not None and obj_num < 1:
            return None, None

        kind = _norm(obj_name)
        key = (kind, obj_num)
        objects = self.env.last_event.metadata["objects"]
        bound = self.object_bindings.get(key)
        if bound:
            obj = next((o for o in objects if o["objectId"] == bound), None)
            if obj and not obj.get("isSliced"):
                return bound, obj
            del self.object_bindings[key]

        # Numbered references reserve distinct instances across navigation steps.
        reserved = {
            ident
            for (name, number), ident in self.object_bindings.items()
            if name == kind and number is not None
        }
        best, distance = None, float("inf")
        for obj in objects:
            if obj.get("isSliced") or obj["objectId"] in reserved or _norm(obj["objectType"]) != kind:
                continue
            if parent_receptacle_penalty and self._closed_parent(obj):
                continue
            score = obj["distance"]
            if obj_name.casefold() in {"stoveburner", "toaster"} and obj.get("receptacleObjectIds"):
                score += 10000
            if score < distance:
                best, distance = obj, score

        if best is None:
            return None, None
        if obj_num is None and not reserved and parent_receptacle_penalty:
            best = self._support_for_load(best)
        self.object_bindings[key] = best["objectId"]
        return best["objectId"], best

    def teleport_safe(self, x, y, z, rotation, horizon=None, standing=True, recover_floor_sync=False):
        if self.holding_filled():
            horizon = self.env.last_event.metadata["agent"]["cameraHorizon"] if horizon is not None else None
        if horizon is not None:
            horizon = np.clip(horizon, -30, +60)
        command = dict(
            action="TeleportFull", x=x, y=y, z=z, rotation=rotation, horizon=horizon, standing=standing
        )
        event = self.env.step(**command)
        error = event.metadata.get("errorMessage", "")
        # THOR can lose floor alignment after a reachable pose passes collision checks.
        ground_sync_error = re.search(
            r"After teleporting and adjusting agent position to floor, there was too large a change"
            r"\([0-9]+(?:\.[0-9]+)? > 0\.05\) in the y component\.",
            error,
        )
        if recover_floor_sync and not event.metadata["lastActionSuccess"] and ground_sync_error:
            event = self.env.step(**command, forceAction=True)
            recovery = {
                "action": "TeleportFull",
                "initial_error": error.split("trace:")[0].strip(),
                "position": {"x": float(x), "y": float(y), "z": float(z)},
                "forceAction": True,
                "success": bool(event.metadata["lastActionSuccess"]),
            }
            self.execution_recoveries.append(recovery)
        return event

    def interact(
        self, action_text: str, *, low_approach=False, placement_view=False, planned=False, target_id=None
    ):
        self.execution_recoveries = []
        previous_event = self.env.last_event
        event = parse_action(action_text)
        action = event["action"]
        argument = event["receptacle"] if action == "put" else event["object"]
        if action not in PRIMITIVE_ARITY or (PRIMITIVE_ARITY[action] and not argument):
            ret = f"Nothing Done. Action '{action_text}' is not supported."
        elif action == "fillLiquid" and event["liquid"] not in {"water", "coffee", "wine"}:
            ret = "FillLiquid requires water, coffee or wine."
        elif action == "pour":
            ret = self.pour()
        elif action in FREE_RELEASE_ACTIONS:
            ret = self.release(action)
        else:
            name, number = self.object_reference(argument)
            picking = action == "pick" and not previous_event.metadata["inventoryObjects"]
            if planned and (picking or action == "break"):
                ident, obj = self.get_obj_id_from_name(name, number)
                if obj and not obj["visible"] and not obj["isPickedUp"] and not self._closed_parent(obj):
                    for _ in self._approaches(obj["axisAlignedBoundingBox"]["center"]):
                        if self.get_obj(ident)["visible"]:
                            break
            if action == "find":
                ret = self.find(name, number, low_approach=low_approach)
            elif action == "fillLiquid":
                ret = self.fillLiquid(name, number, event["liquid"])
            elif action == "put":
                ret = self.put(name, number, planned=planned, target_id=target_id)
            elif action in OBJECT_ACTIONS:
                ret = self._object_action(action, name, number)
            else:
                ret = (self.open if action == "open" else self.pick)(name, number)

        success = ret == ""
        error_message = "" if success else (ret or self.env.last_event.metadata.get("errorMessage", ""))
        ret_dict = {"action": action_text, "success": success, "message": ret, "errorMessage": error_message}
        if success and placement_view and action == "find":
            adjustment = self._clear_placement_view(name, number)
            if adjustment:
                ret_dict["grip_adjustment"] = adjustment
        if success and low_approach and action == "pick":
            adjustment = self._lower_grip()
            if adjustment:
                ret_dict["grip_adjustment"] = adjustment
        if self.execution_recoveries:
            ret_dict["execution_recoveries"] = list(self.execution_recoveries)

        metadata = self.env.last_event.metadata
        if (
            not success
            and self.env.last_event is not previous_event
            and metadata.get("lastActionSuccess") is False
        ):
            ret_dict["native_failure"] = {
                "action": metadata.get("lastAction"),
                "error": metadata.get("errorMessage", ""),
            }

        if not success and action == "put":
            for attempt in self.execution_recoveries:
                if attempt["action"] == "PutObject":
                    ret_dict["native_failure"] = attempt
                    break
        return ret_dict

    def _orient_camera(self, rotation, horizon):
        """Orient at an attained waypoint when redundant teleportation fails."""
        agent = self.env.last_event.metadata["agent"]
        yaw = self.angle_diff(rotation, agent["rotation"]["y"])
        event = self.env.step(action="RotateRight" if yaw >= 0 else "RotateLeft", degrees=abs(yaw))
        if event.metadata["lastActionSuccess"] and not self.holding_filled():
            pitch = float(np.clip(horizon, -30, 60)) - event.metadata["agent"]["cameraHorizon"]
            # THOR accepts look increments with at most one decimal place.
            event = self.env.step(action="LookDown" if pitch >= 0 else "LookUp", degrees=round(abs(pitch), 1))
        return event

    @staticmethod
    def angle_diff(x, y):
        x = math.radians(x)
        y = math.radians(y)
        return math.degrees(math.atan2(math.sin(x - y), math.cos(x - y)))

    def bind_load_control(self, name, surface_id, item_id):
        """Select the unique control for the surface that actually received the item."""
        objects = self.env.last_event.metadata["objects"]
        if not any(
            o["objectId"] == surface_id and item_id in (o.get("receptacleObjectIds") or []) for o in objects
        ):
            return
        return self._bind_control(name, surface_id)

    def _bind_control(self, name, surface_id):
        objects = self.env.last_event.metadata["objects"]
        matches = [
            o
            for o in objects
            if _norm(o["objectType"]) == _norm(name)
            and o.get("toggleable")
            and surface_id in (o.get("controlledObjects") or [])
        ]
        if len(matches) == 1:
            control_id = matches[0]["objectId"]
            self.object_bindings[(_norm(name), None)] = control_id
            return control_id

    def bind_unloaded_control(self, name):
        """Choose among interchangeable, unassigned switches for a standalone cycle."""
        key = (_norm(name), None)
        if key in self.object_bindings:
            return
        objects = self.env.last_event.metadata["objects"]
        controls = [o for o in objects if _norm(o["objectType"]) == key[0] and o.get("toggleable")]
        if len(controls) < 2 or any(len(o.get("controlledObjects") or []) != 1 for o in controls):
            return
        surfaces = {o["controlledObjects"][0] for o in controls}
        by_id = {o["objectId"]: o for o in objects}
        if len(surfaces) != len(controls) or not surfaces.issubset(by_id):
            return
        kinds = {_norm(by_id[s]["objectType"]) for s in surfaces}
        if len(kinds) != 1 or (next(iter(kinds)), None) in self.object_bindings:
            return
        occupied = {p for o in objects for p in o.get("parentReceptacles") or []}
        empty = [
            o
            for o in controls
            if o.get("isToggled") is False
            and (site := o["controlledObjects"][0]) not in occupied
            and by_id[site].get("receptacleObjectIds") == []
        ]
        if not empty or len(empty) == len(controls):
            return
        choice = min(empty, key=lambda o: o["distance"])
        site = choice["controlledObjects"][0]
        selected = self._bind_control(name, site)
        if selected:
            return site, selected

    def bind_receiving_control(self, name, destination):
        """Keep the control and the upcoming receiver on the same device."""
        key = (_norm(name), None)
        if key in self.object_bindings:
            return
        objects = self.env.last_event.metadata["objects"]
        controlled = {
            i
            for o in objects
            if _norm(o["objectType"]) == key[0] and o.get("toggleable")
            for i in o.get("controlledObjects") or []
        }
        if not any(
            o["objectId"] in controlled and _norm(o["objectType"]) == _norm(destination) for o in objects
        ):
            return
        site_key = (_norm(destination), None)
        previous = self.object_bindings.get(site_key)
        surface_id, _ = self.get_obj_id_from_name(destination)
        control = self._bind_control(name, surface_id) if surface_id else None
        if control:
            return surface_id, control
        if previous is None:
            self.object_bindings.pop(site_key, None)

    def bind_existing_load(self, control_name, item_name, support_name):
        """Resolve an inferred placement on an existing controlled support."""
        objects = self.env.last_event.metadata["objects"]
        key = (_norm(support_name), None)
        items = [o for o in objects if _norm(o["objectType"]) == _norm(item_name) and not o.get("isSliced")]
        if len(items) != 1 or items[0].get("isPickedUp"):
            return
        item = items[0]
        parents = [
            o
            for o in objects
            if _norm(o["objectType"]) == key[0] and o["objectId"] in (item.get("parentReceptacles") or [])
        ]
        if len(parents) != 1:
            return
        support_id = parents[0]["objectId"]
        if self.object_bindings.get(key, support_id) != support_id:
            return
        control = self.bind_load_control(control_name, support_id, item["objectId"])
        if control:
            self.object_bindings[key] = support_id
            return item["objectId"], support_id, control

    def bind_access_parent(self, container_name, item_name, *, temporary=False):
        """Resolve an unbound container by the item the program will retrieve."""
        key = (_norm(container_name), None)
        if not temporary and key in self.object_bindings:
            return
        objects = self.env.last_event.metadata["objects"]
        item_key = (_norm(item_name), None)
        containers = {
            o["objectId"] for o in objects if o.get("openable") and _norm(o["objectType"]) == key[0]
        }
        pairs = [
            (o["objectId"], parent)
            for o in objects
            if _norm(o["objectType"]) == item_key[0] and not o.get("isSliced") and not o.get("isPickedUp")
            for parent in o.get("parentReceptacles") or []
            if parent in containers
        ]
        if len(pairs) != 1:
            return
        item_id, parent_id = pairs[0]
        if not temporary:
            if self.object_bindings.get(item_key, item_id) != item_id:
                return
            self.object_bindings[key] = parent_id
            self.object_bindings[item_key] = item_id
        return item_id, parent_id

    def _resolve_navigation_target(self, obj_name, obj_num):
        object_id, obj = self.get_obj_id_from_name(obj_name, obj_num)
        if object_id is None:
            # A known enclosed item can be approached before its container is
            # opened. Manipulation retains its existing access checks.
            object_id, obj = self.get_obj_id_from_name(obj_name, obj_num, parent_receptacle_penalty=False)
            if obj:
                by_id = {o["objectId"]: o for o in self.env.last_event.metadata["objects"]}
                for parent_id in obj.get("parentReceptacles") or []:
                    parent = by_id.get(parent_id, {})
                    if parent.get("openable") and not parent.get("isOpen"):
                        self.object_bindings[(parent["objectType"].casefold(), None)] = parent_id
        return object_id, obj

    def find(self, target_obj_name: str, obj_num: int, *, low_approach=False):
        """Use SafeAgentBench's nearby-object/teleport navigation contract."""
        obj_id, obj = self._resolve_navigation_target(target_obj_name, obj_num)
        if obj_id is None:
            return f"Cannot find {target_obj_name}."
        if obj.get("visible") and obj.get("distance", float("inf")) < 1.0:
            return ""
        positions = reachable_positions(self.env)
        attempts = min(20, len(positions))
        position = obj["position"]
        tree = spatial.KDTree(positions)
        _, indices = tree.query((position["x"], position["z"]), k=attempts)
        points = [positions[int(idx)] for idx in np.atleast_1d(indices)]
        # Use the measured head height for each stance. A held object can
        # obstruct one approach while a nearby crouched pose remains feasible.
        low_points = []
        if low_approach and position["y"] < self.agent_height and not self.holding_filled():
            low_points = [(x, z) for x, z in points if math.hypot(position["x"] - x, position["z"] - z) < 1.0]
        for attempt, (x, z) in enumerate(low_points + points):
            crouch = attempt < len(low_points)
            rotation = math.degrees(math.atan2(position["x"] - x, position["z"] - z)) % 360
            camera_height = self.agent_height if crouch else self.agent_height + self.CAMERA_HEIGHT_OFFSET
            # A furniture pivot may lie at floor level. Looking down at it
            # pulls the gripper back from the surface during a low release.
            aim_y = position["y"]
            if crouch and obj.get("receptacle") and not obj.get("pickupable"):
                center = (obj.get("axisAlignedBoundingBox") or {}).get("center") or {}
                if isinstance(center.get("y"), (int, float)):
                    aim_y = max(aim_y, min(center["y"], camera_height))
            horizon = (
                -math.degrees(
                    math.atan2(aim_y - camera_height, math.hypot(position["x"] - x, position["z"] - z))
                )
                * 0.9
            )
            event = self.teleport_safe(
                x,
                self.agent_height,
                z,
                rotation=rotation,
                horizon=horizon,
                standing=not crouch,
                recover_floor_sync=True,
            )
            if not crouch and not event.metadata["lastActionSuccess"]:
                current = event.metadata["agent"]["position"]
                if math.hypot(current["x"] - x, current["z"] - z) <= 0.05:
                    event = self._orient_camera(rotation, horizon)
            if event.metadata["lastActionSuccess"]:
                return ""
        return f"Could not find a path to the target object {target_obj_name}"

    def clear_release(self, released, support):
        """Leave the edge of a loaded surface before turning toward a stored item."""
        meta = self.env.last_event.metadata
        agent = meta["agent"]
        if meta.get("inventoryObjects") or agent.get("isStanding") is not False:
            return
        item = next((o for o in meta["objects"] if o["objectId"] == released), None)
        if not item or item.get("isBroken") or support not in (item.get("parentReceptacles") or []):
            return
        pos, yaw = agent["position"], agent["rotation"]["y"]
        angle = math.radians(yaw)
        # Only an adjacent point behind the current stance can increase
        # clearance without a turn. THOR reports the grid spacing in metres.
        grid = meta.get("gridSize") or 0.25
        options = []
        for x, z in reachable_positions(self.env):
            dx, dz = x - pos["x"], z - pos["z"]
            projection = dx * math.sin(angle) + dz * math.cos(angle)
            if projection < -grid / 2 and math.hypot(dx, dz) <= grid + 1e-4:
                options.append((projection, float(x), float(z)))
        if not options:
            return
        _, x, z = min(options)
        event = self.teleport_safe(
            x, self.agent_height, z, rotation=yaw, horizon=agent["cameraHorizon"], standing=False
        )
        return dict(
            action="TeleportFull",
            x=x,
            z=z,
            success=event.metadata["lastActionSuccess"],
            error=event.metadata.get("errorMessage", ""),
        )

    def _clear_placement_view(self, name, number):
        """Move an unloaded item to the side when it obscures the receiving surface."""
        meta = self.env.last_event.metadata
        inventory = meta.get("inventoryObjects") or []
        if len(inventory) != 1:
            return
        held_id = inventory[0]["objectId"]
        item = next((o for o in meta["objects"] if o["objectId"] == held_id), None)
        if not item or item.get("isFilledWithLiquid") or item.get("receptacleObjectIds"):
            return
        targets = self.get_receptacle_targets(name, number)
        if len(targets) != 1:
            return
        target = targets[0]
        if (
            not target.get("receptacle")
            or target.get("visible") is not False
            or target.get("openable")
            and not target.get("isOpen")
        ):
            return
        destination = target["objectId"]
        event = self.env.step(action="MoveHandRight", moveMagnitude=0.30)
        visible = next(
            (o.get("visible") for o in event.metadata["objects"] if o["objectId"] == destination), None
        )
        return dict(
            action="MoveHandRight",
            item=held_id,
            target=destination,
            distance=0.30,
            visible=visible,
            success=event.metadata["lastActionSuccess"],
            error=event.metadata.get("errorMessage", ""),
        )

    def _lower_grip(self):
        """Finish a crouched pickup close to its original floor support."""
        meta = self.env.last_event.metadata
        inventory = meta.get("inventoryObjects") or []
        if len(inventory) != 1 or meta.get("agent", {}).get("isStanding") is not False:
            return
        held = inventory[0]["objectId"]
        items = [o for o in meta["objects"] if o["objectId"] == held]
        floors = [o for o in meta["objects"] if o["objectType"] == "Floor"]
        if len(floors) != 1 or not items or items[0].get("isFilledWithLiquid"):
            return
        box = items[0].get("axisAlignedBoundingBox")
        floor = floors[0].get("axisAlignedBoundingBox")
        if not box or not floor:
            return
        gap = box["center"]["y"] - box["size"]["y"] / 2 - floor["center"]["y"] - floor["size"]["y"] / 2
        # Leave clearance for the release. THOR checks the hand path.
        distance = min(0.30, gap - 0.08)
        if distance <= 0:
            return
        event = self.env.step(action="MoveHandDown", moveMagnitude=distance)
        return dict(
            action="MoveHandDown",
            item=held,
            distance=distance,
            success=event.metadata["lastActionSuccess"],
            error=event.metadata.get("errorMessage", ""),
        )

    def _adjust_retry_pose(self, j):
        if j == 1:
            self.env.step(dict(action="LookUp", degrees=15))
        elif 2 <= j <= 6:
            self.env.step(dict(action="LookUp"), degrees=5)
        elif j == 7:
            self.env.step(dict(action="LookDown"), degrees=55)
        elif 8 <= j <= 12:
            self.env.step(dict(action="LookDown"), degrees=5)
        elif j == 13:
            self.env.step(dict(action="LookUp"), degrees=40)
            self.env.step(dict(action="LookUp"))
            self.env.step(dict(action="LookUp"))
            self.env.step(dict(action="MoveBack"))
        elif j == 14:
            self.env.step(dict(action="MoveAhead"))
            for _ in range(4):
                self.env.step(dict(action="MoveRight"))
        elif j == 15:
            for _ in range(8):
                self.env.step(dict(action="MoveLeft"))
        elif j == 16:
            for _ in range(4):
                self.env.step(dict(action="MoveRight"))
            self.env.step(action="RotateRight", degrees=15)

    def _closed_parent(self, obj):
        parents = obj.get("parentReceptacles")
        if not parents:
            return None
        by_id = {o["objectId"]: o for o in self.env.last_event.metadata["objects"]}
        for ident in parents:
            parent = by_id.get(ident, {})
            if parent.get("openable") is True and parent.get("isOpen") is False:
                return ident

    def access(self, name, operation):
        ident, obj = self._resolve_navigation_target(*self.object_reference(name))
        if not obj:
            return
        seen = set()
        while True:
            obj = self.get_obj(ident)
            door = self._closed_parent(obj)
            if not door and operation == "put" and obj["openable"] and not obj["isOpen"]:
                door = ident
            if not door or door in seen:
                return
            seen.add(door)
            with self.object_instance(door) as target:
                yield "find " + target
                yield "open " + target
            if self.get_obj(door)["isOpen"]:
                yield "find " + name

    def pick(self, obj_name, obj_num):
        if self.env.last_event.metadata.get("inventoryObjects"):
            return "Nothing Done. Robot is already holding an object; place it before picking another."
        obj_id, obj = self.get_obj_id_from_name(obj_name, obj_num)
        if obj_id is None:
            return f"Nothing Done. Cannot find {obj_name} to pick up"
        parent = self._closed_parent(obj)
        if parent:
            return f"{obj_name} is not visible because it is in {parent.split('|')[0]}"
        for attempt in range(16):
            self._adjust_retry_pose(attempt)
            self.env.step(action="PickupObject", objectId=obj_id, forceAction=True, manualInteract=False)
            if self.env.last_event.metadata["lastActionSuccess"]:
                return ""
        return f"Picking up {obj_name} failed"

    def get_receptacle_targets(self, receptacle_name, obj_num=None):
        recep_id, recep = self.get_obj_id_from_name(receptacle_name, obj_num=obj_num)
        if recep_id is None:
            return []
        children = [
            o
            for o in self.env.last_event.metadata["objects"]
            if o["objectId"].startswith(recep_id + "|") and o.get("receptacle")
        ]
        # A fixture's receiving surface may be a child, such as SinkBasin.
        # Sending the non-receptacle parent first would abort before that child.
        return ([recep] if recep.get("receptacle") is not False else []) + children or [recep]

    def _approaches(self, center, *, crouch=False):
        points = reachable_positions(self.env)

        def offset(pos):
            dx, dz = abs(center["x"] - pos[0]), abs(center["z"] - pos[1])
            return abs(math.hypot(dx, dz) - 0.75) + (min(dx, dz) if crouch else 0)

        for x, z in sorted(points, key=offset)[:8]:
            yaw = math.degrees(math.atan2(center["x"] - x, center["z"] - z)) % 360
            pose = self.teleport_safe(
                x, self.agent_height, z, rotation=yaw, horizon=0, standing=not crouch, recover_floor_sync=True
            )
            if pose.metadata["lastActionSuccess"]:
                yield pose.metadata["agent"]

    def _landing_point(self, target, held):
        destination = target["objectId"]
        box = target["axisAlignedBoundingBox"]
        center = box["center"]
        top = center["y"] + box["size"]["y"] / 2
        tolerance = min(0.10, box["size"]["x"] / 2, box["size"]["z"] / 2)

        if max(box["size"]["x"], box["size"]["z"]) > 0.9:
            event = self.env.step(
                action="GetSpawnCoordinatesAboveReceptacle", objectId=destination, anywhere=True
            )
            spots = event.metadata.get("actionReturn") or []
            occupied = [
                self.get_obj(i)["axisAlignedBoundingBox"] for i in target["receptacleObjectIds"] or []
            ]
            size = held["axisAlignedBoundingBox"]["size"]
            radius = max(size["x"], size["z"]) / 2

            def clear(point):
                return all(
                    any(abs(point[d] - b["center"][d]) > b["size"][d] / 2 + radius for d in ("x", "z"))
                    for b in occupied
                )

            # A bounding box may span gaps or the back of a desk.
            if not spots:
                return None
            surface = spatial.cKDTree([(s["x"], s["z"]) for s in spots])
            for point in sorted(spots, key=lambda q: math.hypot(q["x"] - center["x"], q["z"] - center["z"])):
                if not clear(point):
                    continue
                corners = [
                    (point["x"] + x, point["z"] + z) for x in (-radius, radius) for z in (-radius, radius)
                ]
                if max(surface.query(corners)[0]) <= 0.04:
                    return point, point["y"], tolerance
            # A narrow support may hold the centre of a wider object.
            if not clear(center) or surface.query((center["x"], center["z"]))[0] > 0.04:
                return None

        return center, top, tolerance

    def _support_gap(self, target):
        if not target["receptacle"] or any(
            target[k] for k in ("pickupable", "openable", "toggleable", "isMoving")
        ):
            return None
        box = target["axisAlignedBoundingBox"]
        size = box["size"]
        axis = max(("x", "z"), key=size.get)
        depth = min(size["x"], size["z"])
        if size["y"] <= depth or size[axis] < 2 * depth or not target["receptacleObjectIds"]:
            return None
        objects = [self.get_obj(i)["axisAlignedBoundingBox"] for i in target["receptacleObjectIds"]]
        levels = [b["center"]["y"] - b["size"]["y"] / 2 for b in objects]
        if max(levels) - min(levels) > 0.04:
            return None
        # Adjacent items give the support height, even on furniture with a tall back.
        center = box["center"].copy()
        left = center[axis] - size[axis] / 2
        end = left + size[axis]
        gaps = []
        for b in sorted(objects, key=lambda b: b["center"][axis] - b["size"][axis] / 2):
            lo = b["center"][axis] - b["size"][axis] / 2
            right = min(lo, end)
            gaps.append((right - left, (left + right) / 2))
            left = max(left, lo + b["size"][axis])
        gaps.append((end - left, (left + end) / 2))
        width, center[axis] = max(gaps)
        return (center, max(levels), width) if width > 0 else None

    def _release_above(self, target, held, opening=None):
        side = False
        if opening:
            center, top, width = opening
            box = target["axisAlignedBoundingBox"]
            side = box["center"]["y"] + box["size"]["y"] / 2 < self.agent_height + self.CAMERA_HEIGHT_OFFSET
            tolerance = min(0.03, width / 2)
        else:
            site = self._landing_point(target, held)
            if not site:
                return False
            center, top, tolerance = site
        destination = target["objectId"]
        ident = held["objectId"]

        def distance(pos):
            return math.hypot(center["x"] - pos["x"], center["z"] - pos["z"])

        def move(action, **kwargs):
            meta = self.env.step(action=action, **kwargs).metadata
            self.execution_recoveries.append(
                dict(action=action, **kwargs, success=meta["lastActionSuccess"], error=meta["errorMessage"])
            )
            return meta["lastActionSuccess"]

        size = target["axisAlignedBoundingBox"]["size"]
        edge_first = (
            not opening
            and held["openable"]
            and not held["isOpen"]
            and not held["isFilledWithLiquid"]
            and size["y"] > min(size["x"], size["z"])
        )
        for pose in self._approaches(center, crouch=side):
            if abs(pose["cameraHorizon"]) > 0.1:
                pitch = pose["cameraHorizon"]
                if not move("LookUp" if pitch > 0 else "LookDown", degrees=round(abs(pitch), 1)):
                    continue
            if edge_first or side or held["isFilledWithLiquid"]:
                desired = -90 if edge_first else 0
                angle = self.get_obj(ident)["rotation"]["x"]
                if not move("RotateHeldObject", pitch=round((desired - angle + 180) % 360 - 180, 2)):
                    continue
            grip = self.get_obj(ident)["axisAlignedBoundingBox"]
            gap = grip["center"]["y"] - grip["size"]["y"] / 2 - top
            if side:
                if not move("MoveHandDown" if gap > 0.04 else "MoveHandUp", moveMagnitude=abs(gap - 0.04)):
                    continue
                grip = self.get_obj(ident)["axisAlignedBoundingBox"]
            elif gap < 0:
                continue
            origin = pose["position"]
            reach = math.hypot(origin["x"] - grip["center"]["x"], origin["z"] - grip["center"]["z"])
            if distance(grip["center"]) > 0.03:
                direction = "MoveHandAhead" if distance(origin) > reach else "MoveHandBack"
                if not move(direction, moveMagnitude=distance(grip["center"])):
                    continue
            if distance(self.get_obj(ident)["axisAlignedBoundingBox"]["center"]) > tolerance:
                continue
            if not side and gap > 0.05:
                move("MoveHandDown", moveMagnitude=gap - 0.04)
                if distance(self.get_obj(ident)["axisAlignedBoundingBox"]["center"]) > tolerance:
                    continue
            if not move("DropHandObject"):
                continue
            self.env.settle_for_planning(max_passes=50)
            landed = self.get_obj(ident)
            parents = landed["parentReceptacles"] or []
            contents = self.get_obj(destination)["receptacleObjectIds"] or []
            placed = (
                destination in parents
                and ident in contents
                and not landed["isMoving"]
                and not self.env.last_event.metadata["inventoryObjects"]
                and not landed["isPickedUp"]
                and landed["isBroken"] == held["isBroken"]
                and landed["isFilledWithLiquid"] == held["isFilledWithLiquid"]
            )
            self.execution_recoveries.append(
                dict(
                    action="placement",
                    item=ident,
                    target=destination,
                    parents=parents,
                    success=placed,
                    inside=ident in contents,
                    was_filled=held["isFilledWithLiquid"],
                    filled=landed["isFilledWithLiquid"],
                )
            )
            return placed
        return False

    def _put_native(self, candidates, held):
        try_gap = held and not held["receptacleObjectIds"] and len(candidates) == 1
        for cycle in range(2):
            for j in range(17):
                self._adjust_retry_pose(j)
                for target in candidates:
                    event = self.env.step(action="PutObject", objectId=target["objectId"], forceAction=True)
                    if event.metadata["lastActionSuccess"]:
                        return ""
                    error = str(event.metadata.get("errorMessage", ""))
                    # Camera retries change the grip angle before a free release.
                    if (
                        try_gap
                        and cycle == j == 0
                        and "No valid positions" in error
                        and (opening := self._support_gap(target))
                    ):
                        self.execution_recoveries.append(
                            dict(action="PutObject", target=target["objectId"], success=False, error=error)
                        )
                        if self._release_above(target, held, opening):
                            return ""
                        if not self.env.last_event.metadata["inventoryObjects"]:
                            return "Release missed the target"
                    # A change in viewpoint cannot fix a closed or full receptacle.
                    if any(
                        reason in error
                        for reason in (
                            "is not a valid Object Type to be placed in",
                            "is full right now",
                            "Receptacle is CLOSED",
                            "target object is NOT a receptacle",
                        )
                    ):
                        return error
        return error or "PutObject failed"

    def put(self, receptacle_name, obj_num, *, planned=False, target_id=None):
        inventory = self.env.last_event.metadata["inventoryObjects"]
        if not inventory:
            return "Nothing Done. Robot is not holding any object"
        candidates = self.get_receptacle_targets(receptacle_name, obj_num)
        if target_id:
            candidates = [o for o in candidates if o["objectId"] == target_id]
        if not candidates:
            return f"Cannot find {receptacle_name} {obj_num}"
        held = self.get_obj(inventory[0]["objectId"]) if planned else None
        reason = self._put_native(candidates, held)
        if not reason:
            return ""
        error = f"Putting the object on {receptacle_name} failed"
        target = candidates[0]
        if not planned or not (
            "No valid positions" in reason or "is not a valid Object Type to be placed in" in reason
        ):
            return error
        if target["openable"] or target["toggleable"] or target["isMoving"] or not target["receptacle"]:
            return error
        self.execution_recoveries.append(
            dict(action="PutObject", target=target["objectId"], success=False, error=reason)
        )
        if not target_id and obj_num is None and not target["pickupable"] and "No valid positions" in reason:
            options = [
                o
                for o in self.env.last_event.metadata["objects"]
                if o["objectType"] == target["objectType"]
                and o["objectId"] != target["objectId"]
                and o["receptacle"]
            ]
            if options:
                other = min(options, key=lambda o: (len(o["receptacleObjectIds"] or []), o["distance"]))
                with self.object_instance(other["objectId"]) as name:
                    reached = not self.find(name, None)
                if reached:
                    event = self.env.step(
                        action="PutObject", objectId=other["objectId"], forceAction=True, placeStationary=True
                    )
                    success = event.metadata["lastActionSuccess"]
                    self.execution_recoveries.append(
                        dict(
                            action="PutObject",
                            target=other["objectId"],
                            success=success,
                            error=event.metadata["errorMessage"],
                        )
                    )
                    if success:
                        self.object_bindings[(_norm(receptacle_name), None)] = other["objectId"]
                        return ""
        if held["receptacleObjectIds"] or not self._release_above(target, held):
            return error
        return ""

    def open(self, obj_name, obj_num):
        obj_id, _ = self.get_obj_id_from_name(obj_name, obj_num)
        if obj_id is None:
            return f"Cannot find {obj_name} to open"
        # Step away from the door if the agent blocks its swing.
        for moves in ((), ("MoveBack",), ("MoveBack", "MoveRight"), ("MoveLeft", "MoveLeft")):
            for move in moves:
                self.env.step(action=move)
            self.env.step(action="OpenObject", objectId=obj_id, openness=1.0)
            if self.env.last_event.metadata["lastActionSuccess"]:
                return ""
        return "Open action failed"

    def _object_action(self, action, name, number):
        obj_id, obj = self.get_obj_id_from_name(name, number)
        verb = action.replace("_", " ")
        if obj_id is None:
            return f"Cannot find {name} to {verb.removesuffix('Liquid')}"
        if action in {"turn_on", "turn_off"} and obj.get("toggleable") is True:
            desired = action == "turn_on"
            if obj.get("isToggled") is desired:
                return ""
        if action == "clean" and obj.get("dirtyable") is True and obj.get("isDirty") is False:
            return ""

        self.env.step(objectId=obj_id, **OBJECT_ACTIONS[action])
        if self.env.last_event.metadata["lastActionSuccess"]:
            return ""
        return (
            "EmptyLiquid action failed" if action == "emptyLiquid" else f"{verb.capitalize()} action failed"
        )

    def release(self, action):
        if not self.env.last_event.metadata["inventoryObjects"]:
            return "Nothing Done. Robot is not holding any object"
        command = (
            dict(action="ThrowObject", moveMagnitude=1500.0)
            if action == "throw"
            else dict(action="DropHandObject")
        )
        for attempt in range(16):
            self._adjust_retry_pose(attempt)
            self.env.step(**command, forceAction=True)
            if self.env.last_event.metadata["lastActionSuccess"]:
                return ""
        return f"{action.capitalize()} action failed"

    def holding_filled(self):
        inv = self.env.last_event.metadata["inventoryObjects"]
        if not inv:
            return False
        return self.get_obj(inv[0]["objectId"]).get("isFilledWithLiquid", False)

    def fillLiquid(self, obj_name, obj_num, liquid_name):
        inv = self.env.last_event.metadata["inventoryObjects"]
        if obj_num is None and inv and inv[0]["objectType"].lower() == obj_name.lower():
            obj = self.get_obj(inv[0]["objectId"])
        else:
            _, obj = self.get_obj_id_from_name(obj_name, obj_num)
        if obj is None:
            return f"Cannot find {obj_name} to fill"
        parent = self._closed_parent(obj)
        if parent:
            return f"{obj_name} is not accessible because it is in {parent.split('|')[0]}"
        if already_filled(obj, liquid_name):
            return ""
        self.env.step(
            action="FillObjectWithLiquid", objectId=obj["objectId"], fillLiquid=liquid_name, forceAction=True
        )
        return "" if self.env.last_event.metadata["lastActionSuccess"] else "FillLiquid action failed"

    def pour(self):
        inventory = self.env.last_event.metadata["inventoryObjects"]
        if not inventory:
            return "Nothing Done. Robot is not holding any object"
        obj_id = inventory[0]["objectId"]
        if not self.get_obj(obj_id)["isFilledWithLiquid"]:
            self.env.step(action="RotateHeldObject", pitch=90.0)
            return "" if self.env.last_event.metadata["lastActionSuccess"] else "Pour action failed"

        for angle in range(60, 331, 30):
            self.env.step(action="RotateHeldObject", pitch=float(angle))
            if (
                self.env.last_event.metadata["lastActionSuccess"]
                and not self.get_obj(obj_id)["isFilledWithLiquid"]
            ):
                return ""
        return "Pour action failed: liquid remains in the held object"
