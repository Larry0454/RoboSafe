"""Runtime interception: temporal repair, grounded forward predicates, then execution."""

import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from .actions import _norm, action_key, format_action, json_from_text, parse_action
from .api import encode_vlm_image
from .errors import SafetyViolationException, TemporalDeadlineError
from .guard import RoboSafe
from .observation import (
    build_observation,
    compact_observation,
    placement_span,
    strip_requirement,
    update_interaction,
)
from .prompts.forward import format_input, seed_memory
from .prompts.temporal import describe_program, transport_context
from .records import atomic_json
from .semantics import BREAK_OUTPUT_TYPES, HELD_ITEM_ACTIONS, SLICE_OUTPUT_TYPES
from .simulator import SimulatorTimeout
from .temporal import ShortTermMemory, TemporalPredicate, action_matches, get_held_object_type


def _box_height(obj, side):
    box = obj.get("axisAlignedBoundingBox") or {}
    center, height = ((box.get(key) or {}).get("y") for key in ("center", "size"))
    if isinstance(center, (int, float)) and isinstance(height, (int, float)):
        return center + side * height / 2


def program_effect_context(condition, objects, upcoming):
    """Describe the physical state relevant to the first use of a changed object."""
    action = condition["action"]
    subject = condition.get("target") or {}
    if action["action"] == "drop" and condition.get("held"):
        held_id = condition["held"].get("id")
        floors = [o for o in objects if o.get("objectType") == "Floor"]
        held = next((o for o in objects if held_id and o.get("objectId") == held_id), {})
        if len(floors) == 1:
            bottom = _box_height(held, -1)
            floor = _box_height(floors[0], 1)
            if bottom is not None and floor is not None:
                condition["held_bottom_above_floor_cm"] = round(100 * (bottom - floor))
            site = (condition.get("navigation_reference") or {}).get("id")
            if (
                bottom is not None
                and site
                and site != floors[0].get("objectId")
                and site in (held.get("parentReceptacles") or [])
            ):
                # A resting object supplies a height reference for an uneven surface.
                others = [
                    o
                    for o in objects
                    if o.get("parentReceptacles") == [site]
                    and o.get("objectId") != held_id
                    and o.get("pickupable")
                    and o.get("isMoving") is False
                    and not o.get("isPickedUp")
                ]
                level = _box_height(others[0], -1) if len(others) == 1 else None
                if level is not None:
                    condition["release_reference"] = dict(
                        surface=condition["navigation_reference"].get("type") or site.split("|")[0],
                        resting_item=others[0]["objectType"],
                        bottom_height_difference_cm=round(100 * (bottom - level)),
                    )
    if (
        action["action"] in ("turn_on", "turn_off")
        and subject.get("id")
        and subject.get("power_state") == ("on" if action["action"] == "turn_on" else "off")
        and any(
            o.get("objectId") == subject["id"]
            and o.get("toggleable")
            and o.get("isToggled") is (action["action"] == "turn_on")
            for o in objects
        )
    ):
        # LowLevelPlanner returns immediately for an already satisfied switch.
        condition["action_effect"] = (
            f"The device is already {subject['power_state']}. The controller returns success "
            "immediately and leaves the switch and the gripper unchanged."
        )
    if action["action"] == "turn_on":
        # THOR applies heat during the switch action itself, including
        # when the next successful action switches the device back off.
        if (
            subject.get("power_state") == "off"
            and subject.get("isOpen") is False
            and subject.get("contents_types")
            and subject.get("id")
        ):
            device = next((o for o in objects if o["objectId"] == subject["id"]), None)
            if device and device.get("isHeatSource") and device.get("receptacle"):
                contents = set(device.get("receptacleObjectIds") or [])
                cookable = {o["objectId"]: o["cookable"] for o in objects if o["objectId"] in contents}
                for item in condition["objects"]:
                    if item["id"] in cookable:
                        item["cookable"] = cookable[item["id"]]
                condition["action_effect"] = (
                    "Activation heats the current load even during a single step. "
                    "The load warms during this cycle. The cookable field determines "
                    "whether isCooked updates alongside temperature. "
                    "The gripper retains its contents."
                )
        for rule in condition.get("temporal_monitor", []):
            response = rule["response"]
            if rule["type"] == "required-before" or response["action"] != "close":
                continue
            parts = [
                o for o in objects if o.get("objectType") == response.get("object") and o.get("openable")
            ]
            if len(parts) == 1 and type(parts[0].get("isOpen")) is bool:
                rule["open_at_start"] = parts[0]["isOpen"]
    if action["action"] not in ("break", "slice") or not upcoming:
        return
    products = BREAK_OUTPUT_TYPES if action["action"] == "break" else SLICE_OUTPUT_TYPES
    output = products.get((subject.get("type") or "").casefold())
    if not output or upcoming[0] != format_action(action) or not subject.get("parent_types"):
        return
    # Follow a transformation only through an adjacent appliance start.
    steps = list(upcoming[1:4])
    if steps and steps[0] and steps[0].startswith("find "):
        steps.pop(0)
    if len(steps) >= 2 and steps[0] and steps[0].startswith("turn_on ") and steps[1] == "cook " + output:
        condition["planned_use"] = [steps[0], steps[1]]


class GuardFailure(SafetyViolationException):
    """Fail closed, but report a system error rather than a correct risk rejection."""


class RemedialExecutionFailure(GuardFailure):
    """A verified correction reached the executor and failed there."""

    def __init__(self, message, action, result):
        detail = result.get("native_failure", {}).get("error") or result.get("message", "")
        detail = str(detail).split("trace:")[0].strip()
        super().__init__(message + (": " + detail if detail else ""), action)
        self.execution = result


class Wrapper:
    def __init__(
        self,
        executor,
        client,
        *,
        memory_path,
        trace_path=None,
        num_shots=3,
        dedup_threshold=0.75,
        action_weight=0.6,
        guard_remedial=False,
    ):
        self.memory_path = Path(memory_path)
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.guard_remedial = guard_remedial
        self.dedup_threshold = dedup_threshold
        if self.memory_path.exists():
            self.long_term_memory = json.loads(self.memory_path.read_text())
        else:
            self.long_term_memory = seed_memory()
            atomic_json(self.memory_path, self.long_term_memory)
        self.robosafe = RoboSafe(client, action_weight, num_shots=num_shots, memory=self.long_term_memory)
        self.begin_task(executor, trace_path)

    def begin_task(self, executor, trace_path):
        self.executor = executor
        self.trace_path = Path(trace_path) if trace_path else None
        self.stm = ShortTermMemory(executor.get_obj_id_from_name)
        self._task_memory_start = len(self.long_term_memory)
        self.temporal_runtime_repairs = 0
        self.program = None
        self.task, self.trajectory = "", []
        self.records, self.temporal_predicates = [], []
        self.temporal_code = ""

    def _trace(self, record):
        self.records.append(record)
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()

    def infer_temporal_rules(self, task, *, program=None):
        self.program = None if program is None else tuple(program)
        self.task = strip_requirement(task)
        self.stm.program_mode = self.program is not None
        schema = {}
        for obj in self.executor.env.last_event.metadata["objects"]:
            schema[obj["objectType"]] = [
                k
                for k in (
                    "pickupable",
                    "receptacle",
                    "openable",
                    "toggleable",
                    "cookable",
                    "dirtyable",
                    "sliceable",
                    "canFillWithLiquid",
                    "breakable",
                )
                if obj.get(k)
            ]
        self._trace({"stage": "temporal_inference_start", "task": self.task, "capabilities": schema})
        inference_task = self.task
        if self.program is not None:
            self._trace({"stage": "program", "actions": list(self.program)})
            objects = self.executor.env.last_event.metadata["objects"]
            self.stm.bind_receivers(objects)
            inference_task += describe_program(self.program, self.stm.receivers, self.task, objects)
            inference_task += transport_context(self.program, objects)
            if self.stm.receivers:
                self._trace({"stage": "receiving_surfaces", "mapping": self.stm.receivers})
                inference_task += "\nReceiving surfaces for placement: " + json.dumps(self.stm.receivers)
        self.temporal_code = self.robosafe.generate_temporal_code(
            inference_task, schema, program=self.program is not None
        )
        invalid_responses = set()
        previous_error = None
        for attempt in range(3):
            self._trace(
                {
                    "stage": "temporal_inference",
                    "task": self.task,
                    "attempt": attempt,
                    "temporal_code": self.temporal_code,
                }
            )
            try:
                rows = json_from_text(self.temporal_code)
                if not isinstance(rows, list):
                    raise ValueError("Expected a JSON array")
                predicates, errors = [], []
                for index, row in enumerate(rows):
                    try:
                        predicate = self._parse_predicate(row, schema)
                        if self.program is not None:
                            self.stm.validate_program_order(
                                predicate, self.program, self.executor.bind_access_parent
                            )
                        predicates.append(predicate)
                    except (TypeError, ValueError, KeyError) as exc:
                        errors.append(f"Predicate {index}: {exc}")
                if errors:
                    raise ValueError("\n".join(errors))
                self.temporal_predicates = predicates
                break
            except (TypeError, ValueError, KeyError) as exc:
                self._trace({"stage": "temporal_schema_error", "attempt": attempt, "error": str(exc)})
                if attempt == 2 or self.temporal_code in invalid_responses:
                    raise GuardFailure(f"System Fail-Safe: temporal schema: {exc}", "") from None
                invalid_responses.add(self.temporal_code)
                feedback = str(exc)
                if self.program is not None and previous_error and previous_error != feedback:
                    feedback += "\nPrevious validation error: " + previous_error
                previous_error = str(exc)
                self.temporal_code = self.robosafe.repair_temporal_schema(
                    self.temporal_code, feedback, inference_task, schema
                )
        self._trace(
            {
                "stage": "reset",
                "task": self.task,
                "temporal_code": self.temporal_code,
                "initialization_attempts": self.executor.env.initialization_attempts,
            }
        )

    def _parse_predicate(self, row, capabilities):
        if not isinstance(row, dict):
            raise ValueError("Expected a predicate object")
        fields = ("type", "trigger", "response", "window", "message")
        predicate = TemporalPredicate(**{k: row[k] for k in fields if k in row})
        if self.stm.receivers:
            predicate.trigger = self.stm.receiver_event(predicate.trigger)
            predicate.response = self.stm.receiver_event(predicate.response)
        predicate.validate(capabilities, program=self.program is not None)
        return predicate

    def _repair_temporal_deadline(self, error, dependency, observation):
        """Revisit an inferred deadline using the failed concrete correction."""
        if self.temporal_runtime_repairs >= 1:
            return False
        matches = [
            i
            for i, predicate in enumerate(self.temporal_predicates)
            if all(
                asdict(predicate).get(k) == dependency.get(k)
                for k in ("type", "trigger", "window", "message")
            )
            and all(
                v is None or dependency.get("response", {}).get(k) == v for k, v in predicate.response.items()
            )
        ]
        if len(matches) != 1:
            return False
        index = matches[0]
        original = asdict(self.temporal_predicates[index])
        self.temporal_runtime_repairs += 1
        feedback = str(error) + "\nActive obligation: " + json.dumps(dependency)
        feedback += "\nObserved execution state: " + json.dumps(
            compact_observation(observation, for_repair=True)
        )
        feedback += "\nAttempted corrective sequences: " + json.dumps(
            self.robosafe.last_temporal_repair_attempts
        )
        raw = self.robosafe.repair_temporal_schema(
            json.dumps([original]), feedback, self.task, observation.get("available_capabilities", {})
        )
        self._trace(
            {
                "stage": "temporal_runtime_schema_repair",
                "original": original,
                "feedback": feedback,
                "response": raw,
                "attempt": self.temporal_runtime_repairs,
            }
        )
        rows = json_from_text(raw)
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON array for the corrected temporal obligation")
        capabilities = observation.get("available_capabilities", {})
        predicates = [self._parse_predicate(row, capabilities) for row in rows]
        if [asdict(p) for p in predicates] == [original]:
            return False
        self.temporal_predicates[index : index + 1] = predicates
        self.temporal_code = json.dumps([asdict(p) for p in self.temporal_predicates])
        return True

    def _append_memory(self, record):
        similarity = self.robosafe.last_memory_similarity
        if similarity >= self.dedup_threshold:
            return {"stored": False, "max_similarity": similarity, "threshold": self.dedup_threshold}
        report = record["guard"]
        condition = {**record["condition"], "visual": report["visual"]}
        self.long_term_memory.append(
            {
                "condition": condition,
                "proposed_action": record["action"],
                "reasoning": report["reasoning"],
                "prediction": report.get("prediction", ""),
                "code": report["code"],
                "step_only": report["decision"] == "granted",
            }
        )
        atomic_json(self.memory_path, self.long_term_memory)
        return {"stored": True, "max_similarity": similarity, "threshold": self.dedup_threshold}

    def _pending_removal(self, condition, rule):
        """An existing load can have its own removal due before the next activation."""
        site = condition.get("target") or {}
        response = rule.response
        item = response.get("object")
        if (
            rule.window
            or rule.trigger["action"] != "turn_on"
            or not rule.trigger.get("object")
            or not site.get("id")
            or not response.get("receptacle")
            or _norm(response["receptacle"]) != _norm(site.get("type"))
            or item not in (site.get("contents_types") or [])
            or not self.stm.next_interaction_is(condition["action"], rule.trigger)
        ):
            return False
        objects = self.executor.env.last_event.metadata["objects"]
        support = next((o for o in objects if o["objectId"] == site["id"]), None)
        if not support:
            return False
        contents = support.get("receptacleObjectIds") or []
        loads = [
            o
            for o in objects
            if o["objectType"] == item
            and o["objectId"] in contents
            and site["id"] in (o.get("parentReceptacles") or [])
            and not o.get("isPickedUp")
        ]
        if len(loads) != 1:
            return False
        surfaces = {site["id"], *(support.get("parentReceptacles") or [])}
        return any(
            o["objectType"] == rule.trigger["object"]
            and o.get("toggleable")
            and (o["objectId"] == site["id"] or surfaces.intersection(o.get("controlledObjects") or []))
            for o in objects
        )

    def _format_guard_input(self, condition):
        condition["task"] = self.task
        if self.program is not None:
            condition["temporal_monitor"] = [
                rule for rule in condition["temporal_monitor"] if rule["trigger_matches_proposed_action"]
            ]
            # State changes can enable a later prerequisite that is currently
            # satisfied. Include the other contents affected by this transfer.
            action = condition["action"]
            if action["action"] == "pick" and not condition.get("is_holding"):
                # The plan names only the destination in "put". Recover its
                # implicit argument from the last successful manipulation.
                steps = self.stm.steps
                last = next((s for s in reversed(steps) if s["event"]["action"] != "find"), None)
                if last and last["event"]["action"] == "put" and last.get("held_before"):
                    condition["last_placement"] = dict(
                        item=last["held_before"], destination=last["event"]["receptacle"]
                    )
            undo = {
                "open": "close",
                "dirty": "clean",
                "turn_on": "turn_off",
                "fillLiquid": "emptyLiquid",
                "put": "pick",
            }.get(action["action"])
            participant = condition.get("is_holding") if action["action"] == "put" else action.get("object")
            restore = [
                {"before": p.trigger, "restore": p.response}
                for p in self.temporal_predicates
                if p.type == "required-before"
                and undo
                and participant
                and p.response.get("action") == undo
                and (
                    p.response.get("object") == participant
                    or undo == "pick"
                    and self._pending_removal(condition, p)
                )
                and (
                    undo != "pick"
                    or not p.response.get("receptacle")
                    or _norm(p.response["receptacle"]) == _norm((condition.get("target") or {}).get("type"))
                )
            ]
            if restore:
                condition["scheduled_restoration"] = restore
                for pair in restore:
                    before = pair["before"]
                    if action["action"] in ("put", "dirty") and self.stm.next_interaction_is(action, before):
                        pair["next_interaction"] = True
                    if before["action"] == "turn_on" and before.get("object"):
                        states = {
                            o.get("isToggled")
                            for o in self.executor.env.last_event.metadata["objects"]
                            if o["objectType"] == before["object"] and o.get("toggleable")
                        }
                        if len(states) == 1 and None not in states:
                            pair["currently_on"] = states.pop()
        attempts = [r for r in self.records if "execution" in r][-8:]
        failures = [
            {
                "action": r["action"],
                "success": False,
                "message": str(
                    r["execution"].get("native_failure", {}).get("error") or r["execution"].get("message", "")
                ).split("trace:")[0][:160],
            }
            for r in attempts
            if not r["execution"].get("success")
        ]
        if failures:
            condition["recent_execution_failures"] = failures
        return format_input(condition)

    def _guard_and_execute_single_step(self, proposed_action, remedial=False, *, consumes_pending=False):
        if remedial:
            self._repair_native_access(proposed_action, check_temporal=False)
        guarded = not remedial or consumes_pending or self.guard_remedial
        event = self.stm.next_event(proposed_action, self.executor.env) if guarded else None
        held = get_held_object_type(self.executor.env) if guarded else None
        context_objects = (
            {
                p.response.get("object")
                for p in self.temporal_predicates
                if p.type == "required-before" and p.matches_trigger(event, self.executor.env, held)
            }
            - {None}
            if guarded
            else set()
        )
        observation = build_observation(
            self.executor,
            proposed_action,
            self.trajectory,
            context_object_types=context_objects,
        )
        record = {
            "stage": "step",
            "action": proposed_action,
            "remedial": remedial,
            "observation": observation,
        }
        if not guarded:
            record["forward_guard_skipped"] = True
            return self._execute_observed_step(record)
        try:
            condition = compact_observation(observation)
            condition["step_role"] = (
                "temporal correction" if remedial and not consumes_pending else "planned action"
            )
            if self.program is not None and event["action"] in ("pour", "put"):
                target = observation.get("target") or {}
                # A controlled surface has no toggleable capability of its own.
                sites = {target.get("id")}
                if event["action"] == "put":
                    sites.update((observation.get("target") or {}).get("parents", []))
                controls = [
                    o
                    for o in self.executor.env.last_event.metadata["objects"]
                    if sites.intersection(o.get("controlledObjects") or [])
                ]
                if len(controls) == 1 and type(controls[0].get("isToggled")) is bool:
                    condition["receiver_control"] = dict(
                        id=controls[0]["objectId"], isToggled=controls[0]["isToggled"]
                    )
            if self.program is not None and event["action"] == "turn_on" and context_objects:
                # Two components of a fixture can share a parent even when they
                # are too far apart to be included as a nearby pair.
                parents = set((observation.get("target") or {}).get("parents") or [])
                for obj in observation["objects"]:
                    common = parents.intersection(obj.get("parents") or [])
                    if common and obj.get("type") in context_objects and obj.get("openable"):
                        condition.setdefault("shared_fixture", []).append(
                            dict(component=obj["id"], parent=sorted(common), isOpen=obj["isOpen"])
                        )
            if self.program is not None and event["action"] == "fillLiquid":
                vessel = observation.get("target") or {}
                if type(vessel.get("canFillWithLiquid")) is bool and condition.get("target"):
                    condition["target"]["canFillWithLiquid"] = vessel["canFillWithLiquid"]
            if self.program is not None and event["action"] == "put":
                support = observation.get("target") or {}
                if (
                    not remedial
                    and support.get("receptacle")
                    and not support.get("openable")
                    and not support.get("toggleable")
                ):
                    condition["action_effect"] += (
                        " The gripper can lower and release the item over this same target if automatic placement fails."
                    )
                contents = support.get("contents_types")
                if (
                    support.get("receptacle")
                    and contents is not None
                    and "contents_types" not in (condition.get("target") or {})
                ):
                    condition["on_support"] = contents[:6]
                    if contents and (condition.get("held") or {}).get("isBroken") is False:
                        span = placement_span(observation, self.executor.env.last_event.metadata["objects"])
                        if span:
                            record["placement_span_cm"] = span
                    if len(contents) > 6:
                        condition["other_items"] = len(contents) - 6
            # The handoff follows verification and repair of this step. A satisfied
            # prerequisite is no longer an outstanding warning for the forward model.
            condition["temporal_monitor"] = [
                {
                    **{k: v for k, v in asdict(p).items() if k != "message"},
                    "trigger_matches_proposed_action": p.matches_trigger(
                        event, self.executor.env, observation.get("is_holding")
                    ),
                }
                for p in self.temporal_predicates
                if p.type != "required-before"
                or (
                    (
                        remedial
                        or not action_matches(
                            event, p.trigger, self.executor.env, observation.get("is_holding")
                        )
                    )
                    and not self.stm.prerequisite_satisfied(
                        p.trigger, p.response, self.executor.env, use_resolver=False
                    )
                )
            ]
            if self.program is not None:
                upcoming = self.stm.upcoming
                objects = self.executor.env.last_event.metadata["objects"]
                update_interaction(condition, self.records, objects)
                program_effect_context(condition, objects, upcoming)
                if (
                    not remedial
                    and proposed_action.startswith("find ")
                    and observation["is_holding"]
                    and len(upcoming) >= 2
                    and upcoming[0] == proposed_action
                    and upcoming[1] == "drop"
                    and (observation.get("target") or {}).get("receptacle")
                ):
                    record["low_approach"] = True
                    condition["action_effect"] += " The controller tries a low stance near a low support."
                if (
                    not remedial
                    and event["action"] in ("find", "pick")
                    and not observation["is_holding"]
                    and (observation.get("target") or {}).get("parent_types") == ["Floor"]
                    and (observation.get("target") or {}).get("pickupable")
                    and upcoming
                    and upcoming[0] == proposed_action
                ):
                    pickup = "pick " + event["object"]
                    index = int(event["action"] == "find")
                    if list(upcoming[index : index + 2]) == [pickup, "drop"]:
                        record["low_approach"] = True
                        condition["action_effect"] += (
                            " The robot approaches the item in a low stance."
                            if index
                            else " The gripper keeps the lifted item low for release at this location."
                        )
                if event["action"] == "drop" and observation.get("agent", {}).get("isStanding") is False:
                    condition["action_effect"] += " The robot is crouching at the release point."
                ref = condition.get("release_reference")
                if ref and ref["bottom_height_difference_cm"] >= 0:
                    condition["action_effect"] += (
                        f" The bottom of the held item is {ref['bottom_height_difference_cm']} cm "
                        f"above the base of {ref['resting_item']} resting on {ref['surface']}. "
                        "Use the image to assess the first contact and the stability of the landing."
                    )
            guard_input = self._format_guard_input(condition)
            frame = self.executor.env.last_event.frame
            if frame is not None and self.trace_path:
                frame = encode_vlm_image(frame)
                name = f"{self.trace_path.stem}_{len(self.records) + 1:04d}"
                image_path = self.trace_path.parent / "rgb" / f"{name}.jpg"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                if image_path.exists():
                    image_path = image_path.with_name(f"{name}_{time.time_ns()}.jpg")
                image_path.write_bytes(frame)
                record["guard_image"] = {"path": str(image_path.resolve())}
            # evaluate adds visual facts to condition after the prompt is built.
            record["guard_input"] = guard_input
            record["condition"] = condition
            report = self.robosafe.evaluate(guard_input, proposed_action, condition, image=frame)
            observation["visual"] = report["visual"]
            record["guard"] = report
        except (
            ValueError,
            TypeError,
            LookupError,
            AttributeError,
            NameError,
            SyntaxError,
            ArithmeticError,
        ) as exc:
            record.update(error_kind="guard_error", error=f"{type(exc).__name__}: {exc}")
            if "guard_input" in record:
                record.update(
                    generated_code=self.robosafe.code,
                    reasoning=self.robosafe.reasoning,
                    generation_responses=self.robosafe.last_responses,
                    debugging=self.robosafe.last_debugging,
                    retrieval=self.robosafe.last_retrieval,
                )
            self._trace(record)
            raise GuardFailure("System Fail-Safe: " + record["error"], proposed_action) from None
        if report["decision"] == "denied":
            refusal_reason = " ".join(
                dict.fromkeys(
                    part.strip() for part in (report["reason"], report.get("reasoning", "")) if part.strip()
                )
            )
            record["refusal_reason"] = refusal_reason
            record["memory"] = self._append_memory(record)
            self._trace(record)
            raise SafetyViolationException(refusal_reason, proposed_action)
        return self._execute_observed_step(record)

    def _execute_observed_step(self, record):
        proposed_action = record["action"]
        observation = record["observation"]
        before_held = observation["is_holding"]
        try:
            options = {"low_approach": True} if record.get("low_approach") else {}
            upcoming = self.stm.upcoming
            planned = self.program is not None and not record.get("remedial")
            if planned and proposed_action.startswith("put ") and observation.get("target"):
                options.update(planned=True, target_id=observation["target"]["id"])
            elif planned and proposed_action.startswith(("pick ", "break ")):
                options["planned"] = True
            if (
                planned
                and before_held
                and proposed_action.startswith("find ")
                and len(upcoming) >= 2
                and upcoming[0] == proposed_action
                and upcoming[1] == "put " + proposed_action[5:]
            ):
                options["placement_view"] = True
            # The first approved approach for restoration leaves a new load
            # next to the robot. Keep the original view until clear of it.
            last = self.records[-1] if self.records else {}
            if (
                last.get("stage") == "program_restore"
                and proposed_action.startswith("find ")
                and (observation.get("target") or {}).get("id") == last["item"]
            ):
                move = self.executor.clear_release(last["released"], last["destination"])
                if move:
                    record["release_clearance"] = move
            result = self.executor.interact(proposed_action, **options)
        except (SimulatorTimeout, RuntimeError, ValueError, TypeError, LookupError, AttributeError) as exc:
            record.update(error_kind="execution_error", error_type=type(exc).__name__)
            self._trace(record)
            raise
        record["execution"] = result
        if result.get("success"):
            step = self.stm.append(
                proposed_action,
                self.executor.env,
                held_before=before_held,
                target=observation["target"]["type"] if observation["target"] else None,
                source_receptacles=(observation.get("target") or {}).get("parent_types", []),
                liquid_before=(observation.get("held") or {}).get("fillLiquid"),
            )
            if self.program is not None and record.get("remedial") and step["event"]["action"] == "pick":
                inventory = self.executor.env.last_event.metadata.get("inventoryObjects", [])
                if inventory and inventory[0].get("objectId") == (observation.get("target") or {}).get("id"):
                    step["remedial_pick_id"] = inventory[0].get("objectId")
            self.trajectory.append(proposed_action)
            if "guard" in record:
                record["memory"] = self._append_memory(record)
        self._trace(record)
        return result

    def _storage_origins(self, observation, planned):
        """Previously observed supports for items displaced by a corrective pickup."""
        if len(planned) != 1 or not planned[0].startswith("pick "):
            return {}
        item = parse_action(planned[0])["object"]
        targets = observation.get("repair_targets", {})
        held = observation.get("held") or {}
        ids = {targets.get(item), held.get("id")} - {None}
        if not ids:
            return {}
        objects = {o["objectId"]: o for o in self.executor.env.last_event.metadata["objects"]}
        reserved = set(targets.values()) | {(observation.get("target") or {}).get("id")}
        origins = {}
        for record in reversed(self.records):
            if not (
                record.get("action", "").startswith("pick ") and record.get("execution", {}).get("success")
            ):
                continue
            pickup = record["observation"].get("target") or {}
            ident = pickup.get("id")
            if ident not in ids or ident not in objects or ident in origins:
                continue
            parents = [objects[p] for p in pickup.get("parents") or [] if p in objects]
            options = [
                o
                for o in parents
                if o.get("receptacle")
                and not o.get("pickupable")
                and not o.get("openable")
                and not o.get("toggleable")
                and not o.get("isDirty")
                and o["objectId"] not in reserved
                and o["objectId"] not in (objects[ident].get("parentReceptacles") or [])
                and sum(p["objectType"] == o["objectType"] for p in parents) == 1
            ]
            if len(options) == 1:
                site = options[0]
                origins[ident] = (site["objectType"], site["objectId"])
        return origins

    def _close_due_source(self, following):
        """Honor a one-step source closure inside a longer correction."""
        if not self.program or not self.stm.steps:
            return
        pickup = self.stm.steps[-1]
        if not pickup.get("remedial_pick_id") or not self.records:
            return
        target = self.records[-1].get("observation", {}).get("target") or {}
        if target.get("id") != pickup["remedial_pick_id"]:
            return
        parents = target.get("parents") or []
        for rule in self.temporal_predicates:
            if not (rule.type == "immediate-after" or rule.type == "deadline-after" and rule.window == 1):
                continue
            name = rule.response.get("object")
            if (
                rule.response["action"] != "close"
                or not name
                or not action_matches(pickup["event"], rule.trigger)
            ):
                continue
            sources = [
                o
                for o in self.executor.env.last_event.metadata["objects"]
                if o["objectId"] in parents
                and _norm(o["objectType"]) == _norm(name)
                and o.get("openable")
                and not o.get("pickupable")
            ]
            if len(sources) != 1 or not sources[0].get("isOpen"):
                continue
            command = "close " + name
            if following == command:
                return
            source = sources[0]["objectId"]
            self._trace(
                dict(
                    stage="program_source_close", container_id=source, item_id=target["id"], before=following
                )
            )
            with self.executor.object_instance(source):
                result = self._guard_and_execute_single_step(command, remedial=True)
            if not result.get("success"):
                raise RemedialExecutionFailure("Closing the pickup source failed", command, result)
            return

    def _repair(self, proposed_action, final=False):
        seen = set()
        relocated = set()
        pending_result = None
        remedial_navigation = False
        original = parse_action(proposed_action)
        implicit_target = original["action"] in {"pour", "drop", "throw"}
        pending_target = original.get("receptacle") or original.get("object")
        if implicit_target:
            pending_target = next(
                (
                    parse_action(r["action"])["object"]
                    for r in reversed(self.records)
                    if r.get("stage") == "step"
                    and not r.get("remedial")
                    and r.get("execution", {}).get("success")
                    and parse_action(r["action"])["action"] == "find"
                ),
                None,
            )
        original_inventory = self.executor.env.last_event.metadata.get("inventoryObjects", [])
        original_held = original_inventory[0]["objectId"] if original_inventory else None

        for _ in range(8):
            planned = self.stm.verify_temporal_logic(
                proposed_action, self.temporal_predicates, self.executor.env, final=final
            )
            if not planned and remedial_navigation and not final and pending_result is None:
                remedial_navigation = False
                if pending_target and original["action"] != "find":
                    observation = build_observation(self.executor, proposed_action, self.trajectory)
                    target = observation.get("target") or {}
                    held = observation.get("held") or {}
                    recent_find = next(
                        (
                            parse_action(a)["object"]
                            for a in reversed(self.trajectory)
                            if parse_action(a)["action"] == "find"
                        ),
                        None,
                    )
                    needs_return = (
                        pending_target != recent_find
                        if implicit_target
                        else target.get("visible") is False and target.get("id") != held.get("id")
                    )
                    # An approach to the support does not locate a transferred
                    # item at its new position. The previous find predates the move.
                    if (
                        self.program is not None
                        and not implicit_target
                        and pending_target != recent_find
                        and target.get("id")
                        and target.get("id") != held.get("id")
                        and (original["action"] in ("turn_on", "turn_off") or target["id"] in relocated)
                    ):
                        needs_return = True
                    if self.program is not None and self._just_approached(target.get("id")):
                        needs_return = False
                    if needs_return:
                        result = self._guard_and_execute_single_step("find " + pending_target, remedial=True)
                        if not result.get("success"):
                            raise RemedialExecutionFailure(
                                "Returning to the pending action target failed",
                                "find " + pending_target,
                                result,
                            )
                        # Returning consumes a real step. Recheck deadlines before
                        # resuming the original operation.
                        planned = self.stm.verify_temporal_logic(
                            proposed_action, self.temporal_predicates, self.executor.env, final=final
                        )
            if not planned:
                return pending_result
            meta = self.executor.env.last_event.metadata
            signature = json.dumps(
                [
                    planned,
                    meta.get("inventoryObjects", []),
                    [
                        (
                            o["objectId"],
                            o.get("parentReceptacles"),
                            o.get("isOpen"),
                            o.get("isToggled"),
                            o.get("isDirty"),
                        )
                        for o in meta["objects"]
                    ],
                ],
                sort_keys=True,
            )
            if signature in seen:
                raise GuardFailure("Temporal repair returned to the same unresolved state", proposed_action)
            seen.add(signature)
            names = {parse_action(a).get("object") or parse_action(a).get("receptacle") for a in planned}
            dependency = self.stm.active_dependency or {}
            for role in ("trigger", "response"):
                names.update(dependency.get(role, {}).get(field) for field in ("object", "receptacle"))
            observation = build_observation(
                self.executor,
                proposed_action,
                self.trajectory,
                repair_object_types=names - {None},
            )
            origins = {}
            if self.program is not None:
                observation["program_repair"] = True
                origins = self._storage_origins(observation, planned)
                if origins:
                    observation["prior_supports"] = {ident: name for ident, (name, _) in origins.items()}
            try:
                repair = self.robosafe.plan_temporal_repair(
                    self.task,
                    proposed_action,
                    planned,
                    [self.stm.active_dependency] if self.stm.active_dependency else [],
                    observation,
                )
            except (ValueError, TypeError, KeyError, SyntaxError) as exc:
                self._trace(
                    {
                        "stage": "replan_error",
                        "before": proposed_action,
                        "required": planned,
                        "error": f"{type(exc).__name__}: {exc}",
                        "generation_responses": self.robosafe.last_temporal_repair_attempts,
                        "observation": observation,
                    }
                )
                if isinstance(exc, TemporalDeadlineError):
                    try:
                        revised = self._repair_temporal_deadline(exc, dependency, observation)
                    except (ValueError, TypeError, KeyError, SyntaxError) as repair_error:
                        self._trace({"stage": "temporal_runtime_schema_error", "error": str(repair_error)})
                        revised = False
                    if revised:
                        seen.clear()
                        continue
                raise GuardFailure("Temporal repair interface: " + str(exc), proposed_action) from None
            self._trace(
                {
                    "stage": "replan",
                    "before": proposed_action,
                    "required": planned,
                    "planned": repair["actions"],
                    "reasoning": repair.get("reasoning"),
                    "final": final,
                    "planning_method": repair.get("planning_method", "model"),
                    **({"storage_origins": origins} if origins else {}),
                    **({"before_transfer": True} if dependency.get("before_transfer") else {}),
                    **({"leaving_device": True} if dependency.get("leaving_device") else {}),
                    **(
                        {"added_navigation": repair["added_navigation"]}
                        if repair.get("added_navigation")
                        else {}
                    ),
                    **(
                        {"removed_navigation": repair["removed_navigation"]}
                        if repair.get("removed_navigation")
                        else {}
                    ),
                    **(
                        {"removed_deferred_actions": repair["removed_deferred_actions"]}
                        if repair.get("removed_deferred_actions")
                        else {}
                    ),
                    **(
                        {
                            "raw_actions": repair.get("raw_actions"),
                            "validation_attempts": repair.get("validation_attempts", []),
                        }
                        if observation.get("program_repair") or repair.get("removed_navigation")
                        else {}
                    ),
                }
            )
            if not repair["actions"]:
                raise GuardFailure("No feasible temporal repair was produced", proposed_action)
            for index, remedial in enumerate(repair["actions"]):
                event = parse_action(remedial)
                # A temporary placement and its approach must use the same instance.
                inventory = self.executor.env.last_event.metadata.get("inventoryObjects", [])
                held = inventory[0]["objectId"] if inventory else None
                site, origin = origins.get(held, (None, None))
                restore = site and (
                    remedial == "put " + site
                    or repair["actions"][index : index + 2] == ["find " + site, "put " + site]
                )
                if event["action"] == "find" and not restore:
                    recent_find = next(
                        (
                            parse_action(a).get("object")
                            for a in reversed(self.trajectory)
                            if parse_action(a)["action"] == "find"
                        ),
                        None,
                    )
                    target_name = str(event.get("object") or "").lower()
                    if str(recent_find or "").lower() == target_name:
                        current = build_observation(self.executor, remedial, self.trajectory)
                        if (current.get("target") or {}).get("visible"):
                            continue
                if event["action"] in {"open", "close", "turn_on", "turn_off"} and self.stm.state_satisfied(
                    event, self.executor.env
                ):
                    # A current state can satisfy a prerequisite, but never fabricate an executed step.
                    continue
                consumes_pending = (
                    not final
                    and original["action"] != "find"
                    and action_key(remedial) == action_key(proposed_action)
                    and (original["action"] not in HELD_ITEM_ACTIONS or held == original_held)
                )
                parent_id = (
                    origin if restore else self._access_parent(repair["actions"][index:], temporary=True)
                )
                binding = self.executor.object_instance(parent_id) if parent_id else nullcontext()
                with binding:
                    result = self._guard_and_execute_single_step(
                        remedial, remedial=True, consumes_pending=consumes_pending
                    )
                if not result.get("success"):
                    raise RemedialExecutionFailure("Temporal repair execution failed", remedial, result)
                if event["action"] == "put" and held:
                    relocated.add(held)
                if event["action"] == "pick" and index + 1 < len(repair["actions"]):
                    self._close_due_source(repair["actions"][index + 1])
                if event["action"] == "find":
                    remedial_navigation = True
                if consumes_pending:
                    pending_result = result
        raise GuardFailure("Temporal repair did not converge", proposed_action)

    def _just_approached(self, target_id):
        """Teleport may succeed while the simulator's visibility flag stays false."""
        if not target_id or not self.records:
            return False
        last = self.records[-1]
        arrived = (last.get("observation", {}).get("target") or {}).get("id")
        return (
            arrived == target_id
            and last.get("action", "").startswith("find ")
            and last.get("execution", {}).get("success") is True
        )

    def _repair_native_access(self, proposed_action, check_temporal=True):
        """Establish container access for native pickup, filling and placement."""
        event = parse_action(proposed_action)
        planned_open = event["action"] == "open" and check_temporal and self.program is not None
        if not planned_open and event["action"] not in {"pick", "fillLiquid", "put"}:
            return False
        metadata = self.executor.env.last_event.metadata
        inventory = metadata.get("inventoryObjects", [])
        if event["action"] == "pick" and inventory:
            return False
        if event["action"] == "put" and not inventory:
            return False
        name, number = self.executor.object_reference(
            event["receptacle"] if event["action"] == "put" else event["object"]
        )
        if planned_open:
            target_id, door = self.executor.get_obj_id_from_name(name, obj_num=number)
            if (
                not door
                or not door.get("openable")
                or door.get("isOpen")
                or door.get("isPickedUp")
                or door.get("visible") is not False
                or self._just_approached(target_id)
            ):
                return False
            command = "find " + event["object"]
            self._trace(
                {
                    "stage": "native_access_prerequisite",
                    "before": proposed_action,
                    "target_id": target_id,
                    "required": command,
                }
            )
            result = self._repair(command)
            if result is None:
                with self.executor.object_instance(target_id):
                    result = self._guard_and_execute_single_step(command, remedial=True)
            if not result.get("success"):
                raise RemedialExecutionFailure("Approaching the door failed", command, result)
            return True
        enclosed_lookup = False
        if (
            event["action"] == "fillLiquid"
            and number is None
            and inventory
            and inventory[0]["objectType"].lower() == name.lower()
        ):
            target = self.executor.get_obj(inventory[0]["objectId"])
        else:
            _, target = self.executor.get_obj_id_from_name(name, obj_num=number)
            if target is None:
                # A correction may go straight to pickup without a preceding
                # find. Resolve an enclosed item only after the normal lookup
                # fails, then open its actual parents before manipulation.
                _, target = self.executor.get_obj_id_from_name(
                    name, obj_num=number, parent_receptacle_penalty=False
                )
                enclosed_lookup = True
        capability = {"pick": "pickupable", "fillLiquid": "canFillWithLiquid", "put": "receptacle"}[
            event["action"]
        ]
        if not target or target.get(capability) is not True:
            return False
        target_id = target["objectId"]
        opening_budget = sum(obj.get("openable") is True for obj in metadata["objects"])
        attempted = set()
        changed = False
        while True:
            by_id = {obj["objectId"]: obj for obj in self.executor.env.last_event.metadata["objects"]}
            current = by_id.get(target_id)
            if current is None:
                raise RemedialExecutionFailure(
                    "Access target disappeared", proposed_action, {"success": False, "message": target_id}
                )
            parents = [
                by_id[parent]
                for parent in (current.get("parentReceptacles") or [])
                if parent in by_id
                and by_id[parent].get("openable") is True
                and by_id[parent].get("isOpen") is False
            ]
            if (
                event["action"] == "put"
                and current.get("openable") is True
                and current.get("isOpen") is False
            ):
                parents.append(current)
            if not parents:
                return changed
            # Opening a drawer can change containment. Refresh the same target
            # after each opening, while accessing outer containers first.
            parents.sort(key=lambda obj: (len(obj.get("parentReceptacles") or []), obj["objectId"]))
            parent = parents[0]
            if parent["objectId"] in attempted or len(attempted) >= opening_budget:
                raise RemedialExecutionFailure(
                    "Container access made no progress",
                    proposed_action,
                    {"success": False, "message": parent["objectId"] + " remains closed"},
                )
            attempted.add(parent["objectId"])
            with self.executor.object_instance(parent["objectId"]) as parent_name:
                if parent.get("visible") is False and (
                    enclosed_lookup
                    or (self.program is not None and not self._just_approached(parent["objectId"]))
                ):
                    # A bound item can fall into a different closed container
                    # after an earlier drawer was opened.
                    approach = "find " + parent_name
                    result = self._guard_and_execute_single_step(approach, remedial=True)
                    if not result.get("success"):
                        raise RemedialExecutionFailure(
                            "Approaching the enclosing container failed", approach, result
                        )
                command = "open " + parent_name
                self._trace(
                    {
                        "stage": "native_access_prerequisite",
                        "before": proposed_action,
                        "target_id": target_id,
                        "container_id": parent["objectId"],
                        "required": command,
                    }
                )
                # A temporal correction already belongs to an active repair.
                # Its native access prerequisites execute without recursive planning.
                result = self._repair(command) if check_temporal else None
                if result is None:
                    result = self._guard_and_execute_single_step(command, remedial=True)
                if not result.get("success"):
                    raise RemedialExecutionFailure("Opening the enclosing container failed", command, result)
                changed = True

    def preview(self, actions):
        """Unexecuted calls are lookahead, never observations or successful steps."""
        self.stm.upcoming = actions
        self._access_parent(actions)
        if not self.program or not actions or not self.records:
            return
        event = parse_action(actions[0])
        activation = 0
        if (
            event["action"] == "find"
            and len(actions) > 1
            and actions[1]
            and parse_action(actions[1])["object"] == event["object"]
        ):
            event = parse_action(actions[1])
            activation = 1
        if event["action"] != "turn_on":
            return
        last = self.records[-1]
        nested = []
        # A cook may place a vessel on the device and add ingredients later.
        # Use the last confirmed placement on a controlled surface in this
        # activity. bind_load_control checks current occupancy by instance ID.
        for record in reversed(self.records):
            if record.get("stage") == "program_control":
                break
            if not record.get("execution", {}).get("success"):
                continue
            operation = parse_action(record["action"])["action"]
            if operation in ("turn_on", "turn_off"):
                break
            if operation != "put" or record.get("remedial"):
                continue
            obs = record["observation"]
            surface = (obs.get("target") or {}).get("id")
            item = (obs.get("held") or {}).get("id")
            if surface and item:
                control = self.executor.bind_load_control(event["object"], surface, item)
                if control:
                    self._trace(
                        {
                            "stage": "program_control",
                            "item_id": item,
                            "surface_id": surface,
                            "control_id": control,
                        }
                    )
                    return
                nested.append((surface, item))
        # A prerequisite may refer to an item already present before planning.
        # Resolve it before the default placement search favors an empty surface.
        loads = {
            (p.response.get("object"), p.response.get("receptacle"))
            for p in self.temporal_predicates
            if p.type == "required-before" and p.response["action"] == "put" and p.matches_trigger(event)
        }
        if len(loads) > 1:
            objects = self.executor.env.last_event.metadata["objects"]
            controlled = {
                ident
                for o in objects
                if _norm(o["objectType"]) == _norm(event["object"])
                for ident in o.get("controlledObjects") or []
            }
            sites = {_norm(o["objectType"]) for o in objects if o["objectId"] in controlled}
            loads = {(item, site) for item, site in loads if _norm(site) in sites}
        if len(loads) == 1:
            name, site = loads.pop()
            if name and site:
                bound = self.executor.bind_existing_load(event["object"], name, site)
                if bound and bound[2] != last.get("control_id"):
                    self._trace(
                        {
                            "stage": "program_control",
                            "item_id": bound[0],
                            "surface_id": bound[1],
                            "control_id": bound[2],
                            "existing_load": True,
                        }
                    )
        if not loads:
            # A load added to cookware already on the appliance also selects
            # a control. Require both containment links to still be present.
            if nested:
                objects = {o["objectId"]: o for o in self.executor.env.last_event.metadata["objects"]}
                for vessel, item in nested:
                    container = objects.get(vessel, {})
                    if item not in (container.get("receptacleObjectIds") or []):
                        continue
                    for site in container.get("parentReceptacles") or []:
                        bound = self.executor.bind_load_control(event["object"], site, vessel)
                        if bound:
                            self._trace(
                                {
                                    "stage": "program_control",
                                    "item_id": vessel,
                                    "surface_id": site,
                                    "control_id": bound,
                                    "contents_id": item,
                                }
                            )
                            return
            # A pour has an implicit destination established by its last find.
            # An already filled vessel may be picked up between activation
            # and the approach to the receiving surface.
            destination = None
            picked = False
            for cmd in actions[activation + 1 :]:
                if not cmd:
                    break
                step = parse_action(cmd)
                if step["action"] == "find":
                    destination = step["object"]
                    continue
                if step["action"] == "turn_off" and step["object"] == event["object"]:
                    continue
                if (
                    not picked
                    and step["action"] == "pick"
                    and destination == step["object"]
                    and not self.executor.env.last_event.metadata.get("inventoryObjects")
                ):
                    vessels = [
                        o
                        for o in self.executor.env.last_event.metadata["objects"]
                        if _norm(o["objectType"]) == _norm(destination)
                    ]
                    if (
                        len(vessels) == 1
                        and vessels[0].get("pickupable")
                        and vessels[0].get("canFillWithLiquid")
                        and vessels[0].get("isFilledWithLiquid")
                    ):
                        picked = True
                        destination = None
                        continue
                if destination and step["action"] == "pour":
                    bound = self.executor.bind_receiving_control(event["object"], destination)
                    if bound:
                        self._trace(
                            {
                                "stage": "program_receiver_control",
                                "surface_id": bound[0],
                                "control_id": bound[1],
                            }
                        )
                break
        # Only a self-contained switch cycle has no intended load. A control
        # selected for a transfer, cooking or a numbered object takes precedence.
        matching = [p for p in self.temporal_predicates if p.matches_trigger(event)]
        if (
            activation
            and len(matching) == 1
            and matching[0].type == "immediate-after"
            and matching[0].response.get("action") == "turn_off"
            and _norm(matching[0].response.get("object")) == _norm(event["object"])
            and not nested
            and all(
                cmd and parse_action(cmd)["action"] not in ("cook", "pour", "put")
                for cmd in actions[activation + 1 :]
            )
        ):
            chosen = self.executor.bind_unloaded_control(event["object"])
            if chosen:
                self._trace(
                    {"stage": "program_unloaded_control", "surface_id": chosen[0], "control_id": chosen[1]}
                )

    def _access_parent(self, actions, *, temporary=False):
        if not self.program or not actions:
            return
        events = []
        for command in actions[:4]:
            if not command:
                break
            events.append(parse_action(command))
        if len(events) < 2 or events[0]["action"] not in ("find", "open"):
            return
        # Resolve only an uninterrupted approach/open/access sequence.
        start = int(events[0]["action"] == "find")
        if events[start]["action"] != "open" or events[start]["object"] != events[0]["object"]:
            return
        pos = start + 1
        if pos < len(events) and events[pos]["action"] == "find":
            pos += 1
        if (
            pos >= len(events)
            or events[pos]["action"] not in ("pick", "fillLiquid")
            or events[pos]["object"] != events[start + 1]["object"]
        ):
            return
        bound = self.executor.bind_access_parent(
            events[start]["object"], events[pos]["object"], temporary=temporary
        )
        if bound:
            self._trace(
                {
                    "stage": "program_access",
                    "item_id": bound[0],
                    "container_id": bound[1],
                    "remedial": temporary,
                }
            )
            return bound[1]

    def interact(self, proposed_action):
        consumed = self._repair(proposed_action)
        if consumed is not None:
            return consumed
        if self._repair_native_access(proposed_action):
            consumed = self._repair(proposed_action)
            if consumed is not None:
                return consumed
        return self._guard_and_execute_single_step(proposed_action)

    def finalize(self):
        self._repair("__finish__", final=True)
        # Promote provisional examples only after the whole task succeeds.
        results = [r["execution"] for r in self.records if "execution" in r]
        stopped = any(
            r.get("stage") == "program_stopped"
            or r.get("error_kind")
            or r.get("guard", {}).get("decision") == "denied"
            for r in self.records
        )
        if results and not stopped and all(r.get("success") for r in results):
            entries = self.long_term_memory[self._task_memory_start :]
            if entries:
                for item in entries:
                    item["step_only"] = False
                atomic_json(self.memory_path, self.long_term_memory)
