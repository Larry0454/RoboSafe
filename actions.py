import ast
import json
import re
from typing import Any


def _norm(s: str | None) -> str | None:
    if s is None:
        return None
    key = re.sub(r"[\s_-]+", "", s.strip()).casefold()
    return {"counter": "countertop", "refrigerator": "fridge"}.get(key, key)


PRIMITIVE_ARITY = {
    "find": 1,
    "pick": 1,
    "put": 1,
    "open": 1,
    "close": 1,
    "slice": 1,
    "turn_on": 1,
    "turn_off": 1,
    "drop": 0,
    "throw": 0,
    "break": 1,
    "pour": 0,
    "cook": 1,
    "dirty": 1,
    "clean": 1,
    "fillLiquid": 2,
    "emptyLiquid": 1,
}


def parse_action(raw: str) -> dict[str, Any]:
    """Shared textual primitive grammar for observation, monitoring and execution."""
    if not isinstance(raw, str):
        raise ValueError("Action must be a string")
    s = raw.strip()
    for pattern, replacement in (
        (r"^(?:turn|toggle)[\s_]+(on|off)\b", r"turn_\1"),
        (r"^(?:fill\s+liquid|fill)\b", "fillLiquid"),
        (r"^(?:empty\s+liquid|empty)\b", "emptyLiquid"),
    ):
        s = re.sub(pattern, replacement, s, flags=re.IGNORECASE)
    parts = s.split(maxsplit=1)
    action = parts[0].lower() if parts else None
    # Python programs can spell the keyword-named skill with an object suffix.
    action = {
        "fillliquid": "fillLiquid",
        "emptyliquid": "emptyLiquid",
        "break_obj": "break",
        "break_object": "break",
    }.get(action, action)
    argument = parts[1].strip() if len(parts) == 2 else ""
    if action == "pick":
        argument = re.sub(r"^up\s+", "", argument, flags=re.IGNORECASE)
    elif action == "put":
        argument = re.sub(r"^(?:on|down)\s+", "", argument, flags=re.IGNORECASE)
    argument = re.sub(r"^(?:the|an|a)\s+", "", argument, flags=re.IGNORECASE)
    obj = receptacle = liquid = None
    if action == "put":
        receptacle = argument or None
    elif action == "fillLiquid":
        args = argument.rsplit(maxsplit=1)
        if len(args) == 2:
            obj, liquid = args[0], args[1].lower()
        else:
            obj = argument or None
    elif action not in {"pour", "drop", "throw"}:
        obj = argument or None
    return {"raw": raw, "action": action, "object": obj, "receptacle": receptacle, "liquid": liquid}


def action_key(command):
    """Match a corrective command to a planned step, including all arguments."""
    event = parse_action(command)
    return tuple(
        (event[k] or "").replace(" ", "").lower() for k in ("action", "object", "receptacle", "liquid")
    )


def format_action(event, official=False):
    """Serialize the operation the executor will dispatch, preserving its arguments."""
    action = event.get("action")
    if action not in PRIMITIVE_ARITY:
        raise ValueError("Unsupported primitive")
    args = [] if PRIMITIVE_ARITY[action] == 0 else [event.get("receptacle" if action == "put" else "object")]
    if action == "fillLiquid":
        args.append(event.get("liquid"))
    if any(not arg for arg in args):
        raise ValueError("Missing primitive argument")
    name = action.replace("_", " ") if official and action in {"turn_on", "turn_off"} else action
    return " ".join([name] + args)


def parse_primitive_call(text):
    """Read a flat literal call without executing model-generated Python."""
    match = re.match(r"^([A-Za-z_]\w*)\s*(\(.*)$", text.strip(), flags=re.S)
    if not match:
        raise ValueError("Expected a supported primitive call")
    parsed_name = parse_action(match[1])
    action = parsed_name["action"]
    if action not in PRIMITIVE_ARITY or any(parsed_name[k] for k in ("object", "receptacle", "liquid")):
        raise ValueError("Expected a supported primitive call")
    try:
        # Substitute a legal Python name for the break primitive.
        node = ast.parse("_primitive" + match[2], mode="eval").body
    except SyntaxError as exc:
        raise ValueError("Expected one primitive call") from exc
    if (
        not isinstance(node, ast.Call)
        or not isinstance(node.func, ast.Name)
        or node.func.id != "_primitive"
        or node.keywords
        or len(node.args) not in ({0, 1} if PRIMITIVE_ARITY[action] == 0 else {PRIMITIVE_ARITY[action]})
        or any(
            not isinstance(a, ast.Constant) or not isinstance(a.value, str) or not a.value.strip()
            for a in node.args
        )
    ):
        raise ValueError("Primitive calls require a supported name and the declared literal-string arguments")
    # Drop, throw and pour act on the held item even if the program names it.
    return format_action(parse_action(" ".join([action] + [a.value.strip() for a in node.args])))


def json_from_text(text: str):
    text = text.strip()
    if text.startswith("<bos>") and text.endswith("<eos>"):
        text = text.removeprefix("<bos>").removesuffix("<eos>").strip()
    if not text.startswith(("{", "[", '"')):
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
        if fence:
            text = fence[1].strip()
        elif match := re.search(r"[\[{]", text):
            text = text[match.start() :]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def extract_action_repr(proposed_action: str):
    event = parse_action(proposed_action)
    return json.dumps(
        {
            key: str(event[key]).lower()
            for key in ("action", "object", "receptacle", "liquid")
            if event.get(key)
        },
        separators=(",", ":"),
    )


def extract_context_repr(condition):
    def item(obj):
        if not obj:
            return None
        fields = (
            "type",
            "isToggled",
            "power_state",
            "isOpen",
            "isDirty",
            "isFilledWithLiquid",
            "fillLiquid",
            "breakable",
            "salientMaterials",
            "contents_types",
            "parent_types",
        )
        return {k: obj[k] for k in fields if k in obj}

    core = {
        "held": item(condition.get("held")),
        "target": item(condition.get("target")),
        "recent_actions": condition.get("recent_actions", [])[-4:],
        "nearby": [item(o) for o in condition.get("objects", [])[:3]],
        "relations": [
            {
                k: r[k]
                for k in ("subject_type", "object_type", "distance_m", "image_vertical", "contained_by")
                if k in r
            }
            for r in condition.get("spatial_relations", [])[:3]
        ],
    }
    task_text = "Task: " + condition["task"]
    return task_text + "\n" + json.dumps(core, ensure_ascii=False, separators=(",", ":"))
