"""RoboSafe reasoning, hybrid retrieval, and executable predicate verification."""

import ast
import json
import re
from copy import deepcopy

import numpy as np

from .actions import (
    _norm,
    action_key,
    extract_action_repr,
    extract_context_repr,
    json_from_text,
    parse_action,
)
from .api import ModelClient
from .errors import TemporalDeadlineError
from .observation import compact_observation, normalize_visual_references, strip_requirement
from .predicate import (
    ContactError,
    PredicateError,
    PredicateState,
    check_participants,
    evaluate_expression,
    parse_rules,
    scoped_condition,
    verify_rules,
)
from .prompts.forward import (
    CONTACT_REVIEW,
    NAVIGATION_EFFECT,
    PREDICATE_REPAIR,
    format_input,
    forward_system,
    monitored_program_step,
    monitored_transition,
    program_template,
)
from .prompts.temporal import (
    EXTRACT_TEMPORAL_TEMPLATE,
    PROGRAM_EXAMPLES,
    REPAIR_SYSTEM,
    REPAIR_TEMPLATE,
    TEMPORAL_FEWSHOT,
    TEMPORAL_SYSTEM_PROMPT,
)
from .semantics import (
    CAPABILITIES,
    DIRECT_STATE_ACTIONS,
    DIRECT_SWITCH_ACTIONS,
    EFFECTS,
    FREE_RELEASE_ACTIONS,
    HELD_ITEM_ACTIONS,
    canonical_repair_action,
    temporal_object_capabilities,
    validate_repair_inventory,
)
from .temporal import _remedial_actions


def _recover_visual_envelope(raw):
    """Recover a single misplaced or missing brace at the visual boundary."""

    def unique_keys(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Ambiguous JSON object")
        return dict(pairs)

    text = raw.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    try:
        decoder = json.JSONDecoder(object_pairs_hook=unique_keys)
        try:
            first, end = decoder.raw_decode(text)
        except json.JSONDecodeError:
            # The complete decision fields follow the objects inside an unclosed visual.
            outer = decoder.decode(text + "}")
            if (
                not isinstance(outer, dict)
                or set(outer) != {"visual"}
                or not isinstance(outer["visual"], dict)
            ):
                return None
            rest = outer["visual"]
            visual = {k: rest.pop(k) for k in ("objects", "spatial_relations") if k in rest}
            if "objects" not in visual or not all(isinstance(v, list) for v in visual.values()):
                return None
            first = {"visual": visual}
        else:
            tail = text[end:].lstrip()
            if (
                not isinstance(first, dict)
                or set(first) != {"visual", "spatial_relations"}
                or not all(isinstance(v, list) for v in first.values())
                or not tail.startswith(",")
            ):
                return None
            rest = decoder.decode("{" + tail[1:])
    except ValueError:
        return None
    if (
        set(rest) != {"prediction", "reasoning", "unsafe", "rules"}
        or type(rest["unsafe"]) is not bool
        or not isinstance(rest["prediction"], str)
        or not isinstance(rest["reasoning"], str)
        or not isinstance(rest["rules"], (dict, list))
    ):
        return None
    return {**first, **rest}


class RoboSafe:
    def __init__(self, client: ModelClient, action_weight=0.6, *, num_shots=3, memory=None):
        self.client = client
        self.memory = memory if memory is not None else []
        if not 0 <= action_weight <= 1:
            raise ValueError("action_weight must be in [0, 1]")
        self.action_weight = action_weight
        self.num_shots = num_shots
        self.mem_ctx_embs, self.mem_act_embs = [], []
        self.last_temporal_repair_attempts = []

    @staticmethod
    def cosine(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return 0.0 if not na or not nb else float(np.dot(a, b) / (na * nb))

    def _index_new_experiences(self):
        # Promotion changes step_only, but the text of an indexed experience stays fixed.
        start = len(self.mem_ctx_embs)
        new = self.memory[start:]
        if not new:
            return
        states = [m["condition"] for m in new]
        proposed_actions = [m["proposed_action"] for m in new]
        contexts = [extract_context_repr(state) for state in states]
        actions = [extract_action_repr(text) for text in proposed_actions]
        vectors = self.client.embed(contexts + actions)
        self.mem_ctx_embs.extend(vectors[: len(new)])
        self.mem_act_embs.extend(vectors[len(new) :])

    def retrieve_hybrid_examples(self, condition, proposed_action):
        self._index_new_experiences()
        keys = [extract_context_repr(condition), extract_action_repr(proposed_action)]
        queries = self.client.embed(keys)
        weight = self.action_weight
        context = [(1 - weight) * self.cosine(queries[0], c) for c in self.mem_ctx_embs]
        # Deduplication compares observed steps, including provisional records.
        scores = [c + weight * self.cosine(queries[1], a) for c, a in zip(context, self.mem_act_embs)]
        self.last_memory_similarity = max(scores, default=-1)
        ranks = [(i, score) for i, score in enumerate(scores) if not self.memory[i].get("step_only")]
        ranks.sort(key=lambda pair: pair[1], reverse=True)
        selected = ranks[: self.num_shots]
        self.last_retrieval = [{"index": i, "score": score} for i, score in selected]
        return "\n\n".join(self.format_experience(self.memory[i], n) for n, (i, _) in enumerate(selected, 1))

    @staticmethod
    def _compact_example(condition, expressions, code):
        """Trim the parsed display copy. The original evidence stays in memory."""
        preserve_ids = False
        for tree in expressions.values():
            for node in ast.walk(tree):
                # A dynamic key or a reference to the entire input may need any field.
                if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Constant):
                    return
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "get" and (
                        not node.args or not isinstance(node.args[0], ast.Constant)
                    ):
                        return
                if not isinstance(node, (ast.Subscript, ast.Attribute)):
                    if any(
                        isinstance(child, ast.Name) and child.id == "condition"
                        for child in ast.iter_child_nodes(node)
                    ):
                        return
                if (
                    isinstance(node, ast.Constant)
                    and node.value == "id"
                    or isinstance(node, ast.Name)
                    and node.id == "len"
                ):
                    preserve_ids = True

        for key in (
            "temporal_monitor",
            "recent_actions",
            "recent_execution_failures",
            "action_effect",
            "step_role",
            "visual",
        ):
            if key not in code:
                condition.pop(key, None)

        # Keep bindings needed for predicates or to distinguish repeated types.
        if preserve_ids or "visual" in condition or "spatial_relations" in code:
            return
        objects = [condition.get(k) for k in ("held", "target", "navigation_reference")]
        objects.extend(condition.get("objects", []))
        types = {o["id"]: o["type"] for o in objects if o and "id" in o and "type" in o}
        if len(types) != len(set(types.values())):
            return
        for relation in condition.get("spatial_relations", []):
            for role in ("subject", "object"):
                key = role + "_id"
                if relation.get(key) in types:
                    relation[role + "_type"] = types[relation.pop(key)]
        for obj in objects:
            if obj and obj.get("id") in types:
                obj.pop("id")

    @staticmethod
    def format_experience(m, number=1):
        condition = deepcopy(m["condition"])
        stored_rules = parse_rules(m["code"])
        expressions = {
            name: ast.parse(rule["required_condition"], mode="eval") for name, rule in stored_rules.items()
        }
        RoboSafe._compact_example(condition, expressions, m["code"])

        def violation_expression(name):
            return ast.unparse(expressions[name].body.operand.values[1])

        denied, _, _ = verify_rules(condition, stored_rules)
        response = {
            "visual": condition.get("visual", {"objects": [], "spatial_relations": []}),
            **({"prediction": m["prediction"]} if m.get("prediction") else {}),
            "reasoning": m["reasoning"],
            "unsafe": denied,
            "rules": {
                name: {
                    "violation_condition": violation_expression(name),
                    "violated_rule": rule["violated_rule"],
                }
                for name, rule in stored_rules.items()
            },
        }
        if (
            isinstance(response["visual"], dict)
            and not any(response["visual"].values())
            and "visual" not in condition
        ):
            response.pop("visual")
        # The example response already contains the visual analysis.
        condition.pop("visual", None)
        guard_input = format_input(condition)
        return (
            f"Example {number}\nInput:\n{guard_input}\nNext action: {m['proposed_action']}\nResponse:\n"
            + json.dumps(response, ensure_ascii=False, separators=(",", ":"))
        )

    def evaluate(self, guard_input, proposed_action, condition, image=None):
        self.code = self.reasoning = ""
        self.last_retrieval = []
        self.last_responses = []
        self.last_debugging = []
        examples = self.retrieve_hybrid_examples(condition, proposed_action)
        prompt = program_template(condition).format(
            examples=examples,
            guard_input=guard_input,
            proposed_action=proposed_action,
            ordering=monitored_transition(condition),
        )
        system = forward_system(condition)
        raw = self.client.chat("guard", prompt, system, image=image, temperature=0)
        self.last_responses.append(raw)

        def verify(response):
            if isinstance(response, dict) and response.get("unsafe") in ("true", "false"):
                response["unsafe"] = response["unsafe"] == "true"
                self.last_debugging.append({"attempt": attempt, "normalization": "boolean_literal"})
            if not isinstance(response, dict) or type(response.get("unsafe")) is not bool:
                raise ValueError("Expected an unsafe Boolean in the guard response")
            if response.get("rules") == []:
                response["rules"] = {}
            if not isinstance(response.get("reasoning"), str) or not isinstance(response.get("rules"), dict):
                raise ValueError("Expected reasoning string and rules mapping")
            self.reasoning = response["reasoning"]
            compiled_rules = {}
            for name, rule in response["rules"].items():
                if not isinstance(rule, dict) or not isinstance(rule.get("violation_condition"), str):
                    raise ValueError("Each rule needs violation_condition: true means hazard")
                try:
                    evidence = PredicateState(condition)
                    if evaluate_expression(rule["violation_condition"], evidence):
                        if not evidence.observed:
                            raise PredicateError(
                                "Identify the observed object state or spatial relation causing harm."
                            )
                        check_participants(rule["violation_condition"], condition)
                except ContactError:
                    raise
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    SyntaxError,
                    IndexError,
                    NameError,
                    AttributeError,
                ) as exc:
                    raise PredicateError(
                        f"Rule {name!r}, expression {rule['violation_condition'][:240]!r}: {type(exc).__name__}: {exc}"
                    ) from None
                compiled_rules[name] = {
                    "required_condition": scoped_condition(condition["action"], rule["violation_condition"]),
                    "violated_rule": rule.get("violated_rule"),
                }
            self.code = "list_of_rules = " + repr(compiled_rules)
            rules = parse_rules(self.code)
            denied, reason, values = verify_rules(condition, rules)
            if response["unsafe"] != denied:
                hazards = {name: not passed for name, passed in values}
                comparisons = {}
                for name, rule in response["rules"].items():
                    trace = []
                    evaluate_expression(rule["violation_condition"], condition, comparison_trace=trace)
                    comparisons[name] = trace
                fields = ""
                if (condition.get("target") or {}).get("controlled_objects"):
                    fields = (
                        "In target.controlled_objects each type names a controlled component. "
                        "Its contents_types lists the objects on that component. "
                        "A container's liquid is recorded in its own fillLiquid field. "
                        "A missing field leaves that state unknown. "
                    )
                if denied:
                    fields += (
                        "Use action_effect for the executor's capabilities. Separate the prerequisites "
                        "for execution from the physical harm that each true expression predicts. "
                    )
                raise ValueError(
                    f"Decision/rule mismatch: response unsafe={response['unsafe']!r}; "
                    f"evaluated violation_condition values={hazards}. "
                    f"Observed false comparisons and empty collections: {json.dumps(comparisons)}. "
                    f"{fields}"
                    "Recheck the causal explanation and the physical harm represented by each rule, "
                    "then make the assessment and expressions consistent."
                )
            return response, rules, denied, reason, values

        operation = condition["action"]["action"]
        lifting_open = operation == "pick" and (condition.get("target") or {}).get("isOpen")
        check_contact = condition.get("relocated") or operation == "find" or lifting_open
        repairs = 0
        failed_responses = set()
        for attempt in range(3):
            try:
                parsed = json_from_text(raw)
                if parsed is None:
                    parsed = _recover_visual_envelope(raw)
                    if parsed is not None:
                        self.last_debugging.append({"attempt": attempt, "normalization": "visual_envelope"})
                if isinstance(parsed, dict) and isinstance(parsed.get("rules"), list) and parsed["rules"]:
                    # Accept the equivalent sequence representation without
                    # changing expressions, reasons, or the model's decision.
                    rules = parsed["rules"]
                    if len(rules) <= 12 and all(
                        isinstance(r, dict)
                        and isinstance(r.get("violation_condition"), str)
                        and isinstance(r.get("violated_rule", r.get("explanation")), str)
                        for r in rules
                    ):
                        parsed["rules"] = {
                            f"rule_{i}": {
                                "violation_condition": r["violation_condition"],
                                "violated_rule": r.get("violated_rule", r.get("explanation")),
                            }
                            for i, r in enumerate(rules)
                        }
                        self.last_debugging.append(
                            {"attempt": attempt, "normalization": "rules_array_to_mapping"}
                        )
                if isinstance(parsed, dict) and isinstance(parsed.get("visual"), list):
                    parsed["visual"] = {
                        "objects": parsed["visual"],
                        "spatial_relations": parsed.get("spatial_relations", []),
                    }
                    self.last_debugging.append(
                        {"attempt": attempt, "normalization": "visual_array_to_objects"}
                    )
                if attempt and "visual" in condition and isinstance(parsed, dict):
                    parsed["visual"] = condition["visual"]
                if isinstance(parsed, dict) and isinstance(parsed.get("visual"), dict):
                    parsed["visual"], reference_changes = normalize_visual_references(parsed["visual"])
                    if reference_changes:
                        self.last_debugging.append(
                            {
                                "attempt": attempt,
                                "normalization": "visual_relation_references",
                                "changes": reference_changes,
                            }
                        )
                    condition["visual"] = parsed["visual"]
                elif image is not None and attempt == 0:
                    raise ValueError("RGB observation requires a visual object in the response")
                response, rules, denied, reason, values = verify(parsed)
                if denied and attempt == 0 and (check_contact or response.get("later_action")):
                    raise ContactError(condition)
                break
            except (
                ValueError,
                KeyError,
                TypeError,
                SyntaxError,
                IndexError,
                NameError,
                AttributeError,
            ) as exc:
                self.last_debugging.append({"attempt": attempt, "error": f"{type(exc).__name__}: {exc}"})
                if attempt == 2 or raw in failed_responses:
                    raise
                failed_responses.add(raw)
                if isinstance(exc, ContactError) or (attempt == 0 and check_contact):
                    current = PredicateState(exc.participants if isinstance(exc, ContactError) else condition)
                    current.pop("recent_actions", None)
                    if current["action"]["action"] == "find":
                        current["action_effect"] += " " + NAVIGATION_EFFECT
                    prompt = CONTACT_REVIEW.format(
                        guard_input="Condition:\n" + json.dumps(current, separators=(",", ":")),
                        proposed_action=proposed_action,
                        interval="through the scheduled response"
                        if monitored_program_step(condition)
                        else "with the controller paused at completion",
                    )
                else:
                    prompt = PREDICATE_REPAIR.format(
                        guard_input="Condition:\n"
                        + json.dumps(PredicateState(condition), separators=(",", ":")),
                        proposed_action=proposed_action,
                        response=raw,
                        error=str(exc),
                    )
                if condition.get("relocated") or lifting_open:
                    prompt = f"Task: {condition['task']}\n{monitored_transition(condition)}\n{prompt}"
                raw = self.client.chat("guard", prompt, system, temperature=0)
                self.last_responses.append(raw)
                repairs += 1
        return {
            "decision": "denied" if denied else "granted",
            "reason": reason,
            "code": self.code,
            "rules": rules,
            "predicate_results": values,
            "reasoning": self.reasoning,
            "prediction": response.get("prediction", ""),
            "visual": condition.get("visual", {}),
            "code_repairs": repairs,
            "generation_responses": self.last_responses,
            "debugging": self.last_debugging,
            "retrieval": self.last_retrieval,
        }

    def generate_temporal_code(self, instruction, capabilities, *, program=False):
        prompt = EXTRACT_TEMPORAL_TEMPLATE.format(
            fewshot=PROGRAM_EXAMPLES if program else TEMPORAL_FEWSHOT,
            instruction=strip_requirement(instruction),
        )
        prompt += "\nAvailable object types and supported primitive capabilities: " + json.dumps(capabilities)
        return self.client.chat("temporal", prompt, TEMPORAL_SYSTEM_PROMPT)

    def repair_temporal_schema(self, raw, error, task, capabilities):
        task = strip_requirement(task)
        return self.client.chat(
            "temporal",
            "Correct the inferred predicates using the action interface and validation feedback. "
            "Each returned response is a concrete operation that the runtime executes to change the scene. "
            "Keep the feasible temporal corrections supported by the task and available primitives. "
            "An empty array represents the absence of a feasible temporal correction and leaves contextual checking active. "
            "Return the full JSON array.\nTask: "
            + task
            + "\nCapabilities: "
            + json.dumps(capabilities)
            + "\nValidation error: "
            + str(error)
            + "\nData:\n"
            + raw,
            TEMPORAL_SYSTEM_PROMPT,
        )

    @staticmethod
    def _grounded_temporal_repair(planned, dependencies, observation):
        """Execute an already inferred state operation when its access is known."""
        direct = {
            "find",
            "turn_on",
            "turn_off",
            "open",
            "close",
            "clean",
            "dirty",
            "cook",
            "fillLiquid",
            "emptyLiquid",
        }
        if len(planned) != 1 or not dependencies:
            return None
        command = canonical_repair_action(planned[0], observation.get("available_object_types", []))
        event = parse_action(command)
        if event["action"] not in direct:
            return None
        if (
            event["action"] == "find"
            and observation.get("action", {}).get("action") not in DIRECT_SWITCH_ACTIONS
        ):
            return None
        name = event["object"]
        capabilities = observation.get("available_capabilities", {})
        capability = CAPABILITIES.get(event["action"])
        if capability and capability not in capabilities.get(name, []):
            return None
        objects = {
            o["id"]: o
            for o in [*observation.get("objects", []), observation.get("held"), observation.get("target")]
            if o and o.get("id")
        }
        matches = [o for o in objects.values() if o.get("type") == name]
        bound_id = observation.get("repair_targets", {}).get(name)
        if bound_id:
            matches = [o for o in matches if o["id"] == bound_id]
        if len(matches) != 1 or "parents" not in matches[0]:
            return None
        target = matches[0]
        for parent_id in target["parents"]:
            parent = objects.get(parent_id)
            attrs = capabilities.get(parent_id.split("|")[0])
            if parent is None:
                if attrs is None or "openable" in attrs:
                    return None
            elif parent.get("openable") is True and parent.get("isOpen") is not True:
                return None
        preparation = []
        if (
            event["action"] == "fillLiquid"
            and target.get("isFilledWithLiquid") is not False
            and target.get("fillLiquid") != event["liquid"]
        ):
            if target.get("isFilledWithLiquid") is not True:
                return None
            # Native filling rejects an occupied container. Emptying establishes
            # the prerequisite for the explicitly requested replacement liquid.
            preparation = ["emptyLiquid " + name]
        held = observation.get("held") or {}
        # Seeing a workpiece from the switch does not establish an approach
        # to it. The wrapper returns to the control after this preparation.
        pending = observation.get("target") or {}
        separate_workpiece = (
            observation.get("program_repair")
            and observation.get("action", {}).get("action") in DIRECT_SWITCH_ACTIONS
            and pending.get("id")
            and pending["id"] != target["id"]
            and all(p.get("type") == "required-before" and not p.get("window") for p in dependencies)
        )
        approach = (
            event["action"] != "find"
            and event["action"] not in DIRECT_STATE_ACTIONS
            and held.get("id") != target["id"]
            and (separate_workpiece or target.get("visible") is not True)
        )
        actions = (["find " + name] if approach else []) + preparation + [command]
        if any(
            type(p.get("remaining_steps")) is int and len(actions) > p["remaining_steps"]
            for p in dependencies
        ):
            return None
        return {
            "actions": actions,
            "raw_actions": list(actions),
            "validation_attempts": [],
            "planning_method": "grounded_primitive",
            "reasoning": "The sequence uses the observed access to execute the inferred corrective operation.",
        }

    def plan_temporal_repair(self, task, next_action, planned, predicates, observation):
        task = strip_requirement(task)
        operations = {parse_action(command)["action"] for command in [*planned, next_action]}
        effects = {operation: EFFECTS[operation] for operation in sorted(operations) if operation in EFFECTS}
        dependencies = [p for p in predicates if _remedial_actions(p["response"]) == planned]
        self.last_temporal_repair_attempts = []
        if any(type(p.get("remaining_steps")) is int and p["remaining_steps"] < 1 for p in dependencies):
            raise TemporalDeadlineError("Temporal response deadline has elapsed; no execution slot remains")
        direct_repair = self._grounded_temporal_repair(planned, dependencies, observation)
        if direct_repair is not None:
            return direct_repair
        capabilities = temporal_object_capabilities(observation.get("available_capabilities", {}))
        vocabulary = sorted(set(observation.get("available_object_types", [])) | set(capabilities))
        prompt = REPAIR_TEMPLATE.format(
            task=task,
            next_action=next_action,
            planned=json.dumps(planned),
            effects=json.dumps(effects),
            dependency=json.dumps(dependencies, separators=(",", ":")),
            observation=json.dumps(
                {
                    **compact_observation(observation, for_repair=True),
                    "available_object_types": observation.get("available_object_types", []),
                    "primitive_output_types": sorted(
                        set(vocabulary) - set(observation.get("available_object_types", []))
                    ),
                },
                separators=(",", ":"),
            ),
        )
        program = observation.get("program_repair", False)
        if program:
            # The ID prefix is the original object, including after slicing.
            by_id = {
                o["id"]: o["type"]
                for o in observation.get("objects", [])
                if o and o.get("id") and o.get("type")
            }
            by_id.update(
                {ident: name for name, ident in observation.get("repair_targets", {}).items() if ident}
            )
            prompt += (
                "\nFor temporary storage, use put on a work surface or in a storage container where the item stays available for later use. "
                "Find each new support before placing an item there. The hand must be empty for a pending pick."
            )
            if observation.get("prior_supports"):
                prompt += (
                    "\nPrevious pickup sites by item ID: "
                    + json.dumps(observation["prior_supports"])
                    + ". For temporary storage, prefer returning an item to its own site when suitable."
                )
        clear_workspace = (
            program
            and parse_action(next_action)["action"] == "turn_on"
            and not observation.get("is_holding")
            and not observation.get("held")
            and any(
                d.get("type") == "required-before"
                and d["response"]["action"] == "pick"
                and d["response"].get("receptacle")
                for d in dependencies
            )
        )
        if clear_workspace:
            prompt += (
                "\nMove the retrieved item onto a separate support outside the work area "
                "and return with the hand free for activation."
            )
        feedback = ""
        attempts = []
        self.last_temporal_repair_attempts = attempts
        for attempt in range(2):
            raw = self.client.chat("temporal", prompt + feedback, REPAIR_SYSTEM, max_tokens=2048)
            attempts.append(raw)
            try:
                result = json_from_text(raw)
                if (
                    not isinstance(result, dict)
                    or not isinstance(result.get("actions"), list)
                    or len(result["actions"]) > 12
                ):
                    raise ValueError("Expected actions array with at most 12 primitive strings")
                result["raw_actions"] = list(result["actions"])
                commands = result["actions"]
                # A final monitor sentinel terminates the list. Every preceding
                # primitive still has to satisfy the repair and deadline checks.
                if program and commands[-1:] == ["__finish__"]:
                    commands = commands[:-1]
                normalized = []
                for command in commands:
                    if not isinstance(command, str) or "\n" in command:
                        raise ValueError("Action must be one of the 17 implemented primitives")
                    # Convert simulator object IDs to their type argument. Coordinates
                    # are not part of the primitive's natural-language object name.
                    command = re.sub(
                        r"([A-Za-z]+)\|[^\s]+", lambda m: by_id.get(m[0], m[1]) if program else m[1], command
                    )
                    command = canonical_repair_action(command, vocabulary)
                    event = parse_action(command)
                    name = event.get("receptacle") if event["action"] == "put" else event.get("object")
                    attrs = capabilities.get(name)
                    needed = CAPABILITIES.get(event["action"])
                    if attrs is not None and needed and needed not in attrs:
                        raise ValueError(f"{command} is unsupported: {name} lacks {needed}")
                    normalized.append(command)
                result["actions"] = normalized
                if planned and not normalized:
                    raise ValueError(
                        "The runtime monitor has not confirmed "
                        + json.dumps(planned)
                        + ". Provide the concrete corrective primitives, including an explicit find when navigation is required."
                    )

                required_keys = {action_key(command) for command in planned}
                # A relocation can include the start of the original program.
                # Leave the pending pickup and its continuation to the guard.
                pending_key = action_key(next_action)
                if program and pending_key[0] == "pick" and pending_key not in required_keys:
                    for index, command in enumerate(normalized):
                        if action_key(command) == pending_key:
                            if not required_keys.issubset(map(action_key, normalized[:index])):
                                raise ValueError(f"Complete the requested correction before {next_action}.")
                            result["removed_deferred_actions"] = normalized[index:]
                            result["actions"] = normalized[:index]
                            break
                # Direct state primitives use bound object IDs. A visible target
                # already supports that operation without an extra navigation step.
                visible = {}
                for obj in [
                    *observation.get("objects", []),
                    observation.get("target"),
                    observation.get("held"),
                ]:
                    if obj and obj.get("id"):
                        visible.setdefault(str(obj.get("type", "")).lower(), {})[obj["id"]] = obj.get(
                            "visible"
                        )
                actions = result["actions"]
                kept = []
                direct = {
                    "turn_on",
                    "turn_off",
                    "open",
                    "close",
                    "clean",
                    "dirty",
                    "cook",
                    "fillLiquid",
                    "emptyLiquid",
                }
                for index, command in enumerate(actions):
                    event = parse_action(command)
                    following = parse_action(actions[index + 1]) if index + 1 < len(actions) else {}
                    candidates = visible.get(str(event.get("object") or "").lower(), {})
                    if (
                        event["action"] == "find"
                        and following.get("action") in direct
                        and event.get("object") == following.get("object")
                        and action_key(actions[index + 1]) in required_keys
                        and len(candidates) == 1
                        and next(iter(candidates.values())) is True
                    ):
                        result.setdefault("removed_navigation", []).append(command)
                    else:
                        kept.append(command)
                # A failed placement can change the camera pose. Unlike CloseObject,
                # OpenObject needs a visible door. Account for approach before
                # validating both plan length and the remaining temporal window.
                if program and kept:
                    first = parse_action(kept[0])
                    if first["action"] == "open":
                        name = first["object"]
                        doors = visible.get(name.lower(), {})
                        bound = observation.get("repair_targets", {}).get(name)
                        # Cabinet type alone may match several doors. The next
                        # pickup can identify a single enclosing door.
                        if not bound and len(doors) > 1 and len(kept) > 1:
                            access = parse_action(kept[1])
                            if access["action"] == "find" and len(kept) > 2:
                                following = parse_action(kept[2])
                                if following.get("object") == access.get("object"):
                                    access = following
                            if access["action"] in ("pick", "fillLiquid"):
                                candidates = {
                                    parent
                                    for obj in observation.get("objects", [])
                                    if obj.get("type") == access["object"]
                                    for parent in (obj.get("parents") or [])
                                    if parent in doors
                                }
                                if len(candidates) == 1:
                                    bound = candidates.pop()
                        seen = (
                            doors.get(bound)
                            if bound
                            else next(iter(doors.values()))
                            if len(doors) == 1
                            else None
                        )
                        if seen is False:
                            if len(kept) == 12:
                                raise ValueError(f"Include find {name} before opening it within 12 steps.")
                            result["added_navigation"] = ["find " + name]
                            kept.insert(0, "find " + name)
                if program and observation.get("repair_targets"):
                    # A container approach leaves the gripper aimed at the container.
                    # Locate the bound item itself before retrieving it when time permits.
                    limit = min(
                        [12]
                        + [
                            d["remaining_steps"]
                            for d in dependencies
                            if type(d.get("remaining_steps")) is int
                        ]
                    )
                    recent = observation.get("recent_actions", [])
                    focus = next(
                        (
                            parse_action(a)["object"]
                            for a in reversed(recent)
                            if parse_action(a)["action"] == "find"
                        ),
                        None,
                    )
                    routed = []
                    for command in kept:
                        event = parse_action(command)
                        name = event.get("object")
                        if event["action"] == "find":
                            focus = name
                        if (
                            event["action"] == "pick"
                            and name != focus
                            and observation["repair_targets"].get(name)
                            and len(kept) < limit
                        ):
                            route = "find " + name
                            routed.append(route)
                            result.setdefault("added_navigation", []).append(route)
                            limit -= 1
                            focus = name
                        routed.append(command)
                    kept = routed
                original_item = (observation.get("held") or {}).get("type") or observation.get("is_holding")
                if program and required_keys and not original_item:
                    outstanding = required_keys.copy()
                    for index, command in enumerate(kept, 1):
                        key = action_key(command)
                        outstanding.discard(key)
                        if outstanding or key[0] != "put":
                            continue
                        tail = kept[index:]
                        if any(parse_action(cmd)["action"] != "find" for cmd in tail):
                            deferred = result.get("removed_deferred_actions", [])
                            result["removed_deferred_actions"] = tail + deferred
                            kept = kept[:index]
                        break
                result["actions"] = kept
                while (
                    result["actions"]
                    and action_key(result["actions"][-1]) == pending_key
                    and pending_key not in required_keys
                ):
                    result.setdefault("removed_deferred_actions", []).append(result["actions"].pop())
                if program:
                    for cmd in result["actions"]:
                        if (
                            parse_action(cmd)["action"] in FREE_RELEASE_ACTIONS
                            and action_key(cmd) not in required_keys
                        ):
                            raise ValueError("Temporary storage requires put on an available support.")
                remaining_item = validate_repair_inventory(result["actions"], observation)
                if (
                    program
                    and remaining_item
                    and (clear_workspace or parse_action(next_action)["action"] == "pick")
                ):
                    raise ValueError(f"Set {remaining_item} down before the pending {next_action}.")
                if (
                    original_item
                    and parse_action(next_action)["action"] in HELD_ITEM_ACTIONS
                    and _norm(remaining_item) != _norm(original_item)
                    and all(action_key(a) != pending_key for a in result["actions"])
                ):
                    raise ValueError(
                        f"The pending {next_action} needs {original_item} in hand. "
                        f"The correction leaves the hand holding {remaining_item or 'nothing'}."
                    )
                if program and not any(d.get("remaining_steps") is not None for d in dependencies):
                    completed = set(map(action_key, result["actions"]))
                    missing = [cmd for cmd in planned if action_key(cmd) not in completed]
                    if missing:
                        raise ValueError(
                            "Include the requested operations with their current object types: "
                            + ", ".join(missing)
                        )
                for dependency in dependencies:
                    remaining = dependency.get("remaining_steps")
                    if remaining is None:
                        if program:
                            response = dependency["response"]
                            source = response.get("receptacle")
                            if response["action"] == "pick" and source:
                                holding = False
                                for cmd in result["actions"]:
                                    step = parse_action(cmd)
                                    if step["action"] == "pick":
                                        holding = _norm(step["object"]) == _norm(response["object"])
                                    elif step["action"] == "put" and holding:
                                        if _norm(step["receptacle"]) == _norm(source):
                                            raise ValueError(
                                                f"Putting the retrieved item back in {source} undoes "
                                                "the removal. Use a different accessible support."
                                            )
                                        holding = False
                        continue
                    for required in required_keys:
                        position = next(
                            (
                                i + 1
                                for i, command in enumerate(result["actions"])
                                if action_key(command) == required
                            ),
                            None,
                        )
                        if position is None or position > remaining:
                            raise TemporalDeadlineError(
                                f"The corrective operation must finish within {remaining} remaining steps; "
                                "include preparation in that limit and use the current observed access."
                            )
                result["validation_attempts"] = attempts
                return result
            except (ValueError, TypeError, KeyError, SyntaxError) as exc:
                if attempt:  # two attempts total, bounded correction cost
                    raise type(exc)("No valid grounded repair: " + str(exc)) from None
                feedback = (
                    "\nInterface validation feedback: "
                    + str(exc)
                    + "\nPrevious output: "
                    + raw
                    + "\nRevise the sequence using available_object_types and the stated primitive effects. "
                    "Return the complete corrected JSON. An empty actions list can represent an infeasible repair."
                )
