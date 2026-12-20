"""Validate predicate syntax and evaluate expressions over the current observation."""

import ast
import operator


class PredicateError(ValueError):
    pass


class ContactError(PredicateError):
    def __init__(self, participants):
        super().__init__("Check which participants this operation exposes in the current scene.")
        self.participants = participants


def scoped_condition(action, violation):
    return f"not (condition['action'] == {action!r} and ({violation}))"


class PredicateState(dict):
    context_fields = {"task", "scheduled_restoration", "planned_use"}

    def __init__(self, condition):
        super().__init__(condition)
        for field in self.context_fields:
            self.pop(field, None)
        self.observed = False

    def __getitem__(self, key):
        if key in self.context_fields:
            raise PredicateError(
                f"{key} describes intent or future actions. Test the observed state of this interaction."
            )
        value = super().__getitem__(key)
        if key not in {
            "action",
            "step_role",
            "action_effect",
            "temporal_monitor",
        }:
            self.observed = True
        return value

    def get(self, key, default=None):
        return self[key] if key in self or key in self.context_fields else default


ALLOWED = (
    ast.Expression,
    ast.BoolOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Subscript,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.And,
    ast.Or,
    ast.Not,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Call,
    ast.Attribute,
    ast.GeneratorExp,
    ast.ListComp,
    ast.comprehension,
    ast.Store,
    ast.JoinedStr,
    ast.FormattedValue,
)


def evaluate_expression(expression, condition, *, comparison_trace=None):
    if not isinstance(expression, str) or len(expression) > 8000:
        raise PredicateError("Invalid predicate expression")
    tree = ast.parse(expression, mode="eval")

    # In Boolean expressions, a bare held or target record tests for presence.
    def normalize_presence(node):
        if isinstance(node, ast.BoolOp):
            for i, value in enumerate(node.values):
                if (
                    isinstance(value, ast.Subscript)
                    and isinstance(value.value, ast.Name)
                    and value.value.id == "condition"
                    and isinstance(value.slice, ast.Constant)
                    and value.slice.value in {"held", "target"}
                ):
                    node.values[i] = ast.Compare(
                        left=value, ops=[ast.IsNot()], comparators=[ast.Constant(None)]
                    )
                else:
                    node.values[i] = normalize_presence(value)
        # A BoolOp used as a dictionary value, e.g. (held or {}).get(...), keeps
        # Python's value semantics. Only Boolean operands above are normalized.
        return node

    tree.body = normalize_presence(tree.body)
    ast.fix_missing_locations(tree)
    if len(list(ast.walk(tree))) > 500:
        raise PredicateError("Predicate too complex")
    comprehensions = [n for n in ast.walk(tree) if isinstance(n, (ast.GeneratorExp, ast.ListComp))]
    if len(comprehensions) > 4 or any(len(n.generators) > 2 for n in comprehensions):
        raise PredicateError("At most four bounded comprehensions with two generators each are allowed")
    variables = set()
    for comp in comprehensions:
        for generator in comp.generators:
            if generator.is_async or not isinstance(generator.target, ast.Name):
                raise PredicateError("Invalid comprehension")
            name = generator.target.id
            # The conventional throwaway variable is local to its comprehension.
            # Names of injected helpers and Python internals remain reserved.
            if (name.startswith("_") and name != "_") or name in {"condition", "len", "any", "all"}:
                raise PredicateError("Reserved comprehension variable")
            variables.add(name)
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise PredicateError(f"Unsupported predicate node: {type(node).__name__}")
        if isinstance(node, ast.BoolOp):
            fixed = isinstance(node.op, ast.Or)
            if any(isinstance(term, ast.Constant) and term.value is fixed for term in node.values):
                raise PredicateError(
                    f"The Boolean expression always yields {fixed} in a test. "
                    "Use the observed state that determines the hazard."
                )
        if isinstance(node, ast.FormattedValue) and (node.format_spec is not None or node.conversion != -1):
            raise PredicateError(
                "String interpolation supports data values without formatting or conversions"
            )
        if isinstance(node, ast.Name) and node.id not in {"condition", "len", "any", "all"} | variables:
            raise PredicateError("Unknown name " + node.id + "; observed data is accessed through condition.")
        if isinstance(node, ast.Attribute) and node.attr not in {
            "get",
            "lower",
            "casefold",
            "startswith",
            "endswith",
        }:
            raise PredicateError(
                "Only dictionary get, string normalization and literal prefix/suffix comparisons are allowed"
            )
        if isinstance(node, ast.Call):
            safe_get = isinstance(node.func, ast.Attribute) and (
                node.func.attr == "get" or (node.func.attr in {"lower", "casefold"} and not node.args)
            )
            safe_affix = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"startswith", "endswith"}
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            )
            safe_reducer = (
                isinstance(node.func, ast.Name)
                and node.func.id in {"len", "any", "all"}
                and len(node.args) == 1
            )
            if not (safe_get or safe_affix or safe_reducer) or node.keywords:
                raise PredicateError(
                    "Unsupported call "
                    + ast.unparse(node)[:200]
                    + ". Available calls: dict.get, len/any/all, zero-argument string lower/casefold and literal-string startswith/endswith."
                )

    # Preserve the original exception type while naming the failing data access.
    # This makes validation feedback useful when the full expression is long.
    def checked_access(value, key, source):
        try:
            return value[key]
        except (TypeError, KeyError, IndexError) as exc:
            raise type(exc)(
                f"{exc}; access {source}; container={type(value).__name__}, index={type(key).__name__}"
            ) from None

    operations = {
        "Eq": operator.eq,
        "NotEq": operator.ne,
        "In": lambda a, b: a in b,
        "NotIn": lambda a, b: a not in b,
        "Is": operator.is_,
        "IsNot": operator.is_not,
        "Lt": operator.lt,
        "LtE": operator.le,
        "Gt": operator.gt,
        "GtE": operator.ge,
    }

    def checked_comparison(left, right, operation, source):
        result = operations[operation](left, right)
        if not result and len(comparison_trace) < 4:
            record = {
                "expression": source,
                "left": repr(left)[:160],
                "right": repr(right)[:160],
                "result": bool(result),
            }
            if (
                operation in ("Eq", "In")
                and isinstance(left, str)
                and isinstance(right, str)
                and operations[operation](left.casefold(), right.casefold())
            ):
                record["matches_after_casefold"] = True
            if record not in comparison_trace:
                comparison_trace.append(record)
        return result

    class CheckedAccess(ast.NodeTransformer):
        def visit_Compare(self, node):
            source = ast.unparse(node)[:200]
            node = self.generic_visit(node)
            if comparison_trace is not None and len(node.ops) == 1:
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_checked_comparison", ctx=ast.Load()),
                        args=[
                            node.left,
                            node.comparators[0],
                            ast.Constant(type(node.ops[0]).__name__),
                            ast.Constant(source),
                        ],
                        keywords=[],
                    ),
                    node,
                )
            return node

        def visit_Call(self, node):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"startswith", "endswith"}:
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_string_affix", ctx=ast.Load()),
                        args=[node.func.value, node.args[0], ast.Constant(node.func.attr)],
                        keywords=[],
                    ),
                    node,
                )
            return node

        def visit_Subscript(self, node):
            source = ast.unparse(node)[:160]
            node = self.generic_visit(node)
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_checked_access", ctx=ast.Load()),
                    args=[node.value, node.slice, ast.Constant(source)],
                    keywords=[],
                ),
                node,
            )

    iterator_sources = {
        id(generator): ast.unparse(generator.iter)[:200]
        for comp in comprehensions
        for generator in comp.generators
    }
    tree = CheckedAccess().visit(tree)

    def string_affix(value, affix, operation):
        if type(value) is not str:
            raise PredicateError("Prefix/suffix comparison requires a string value")
        return str.startswith(value, affix) if operation == "startswith" else str.endswith(value, affix)

    # Nested comprehensions share one iteration budget.
    remaining = [10000]

    def bounded_iter(values, source):
        seen = False
        for value in values:
            seen = True
            remaining[0] -= 1
            if remaining[0] < 0:
                raise PredicateError("Predicate iteration budget exceeded")
            yield value
        # Empty any/all inputs never enter their comparison body. Report that
        # observed input without changing Python's empty-iterator semantics.
        if not seen and comparison_trace is not None and len(comparison_trace) < 4:
            record = {"expression": source, "iteration_count": 0}
            if record not in comparison_trace:
                comparison_trace.append(record)

    for comp in comprehensions:
        for generator in comp.generators:
            generator.iter = ast.Call(
                func=ast.Name(id="_bounded_iter", ctx=ast.Load()),
                args=[generator.iter, ast.Constant(iterator_sources[id(generator)])],
                keywords=[],
            )
    ast.fix_missing_locations(tree)
    result = eval(
        compile(tree, "<safety-predicate>", "eval"),
        {
            "__builtins__": {},
            "condition": condition if isinstance(condition, PredicateState) else PredicateState(condition),
            "len": len,
            "any": any,
            "all": all,
            "_bounded_iter": bounded_iter,
            "_checked_access": checked_access,
            "_string_affix": string_affix,
            "_checked_comparison": checked_comparison,
        },
        {},
    )
    if not isinstance(result, bool):
        raise PredicateError("Predicate must return a bool")
    return result


def check_participants(expression, condition):
    if condition["action"]["action"] not in {"put", "pour", "fillLiquid", "turn_on"}:
        return
    target = condition.get("target")
    if not target:
        return
    roots = [target, condition.get("held") or {}, *target.get("controlled_objects", [])]
    components = {part["component"] for part in condition.get("shared_fixture", [])}
    roots.extend(obj for obj in condition["objects"] if obj.get("id") in components)
    participants = {obj["type"] for obj in roots if obj.get("type")}
    for obj in roots:
        participants.update(obj.get("contents_types", []))
    visual = condition.get("visual", {})

    ids = {obj["id"] for obj in roots if "id" in obj}
    ids.update(item["id"] for obj in target.get("controlled_objects", []) for item in obj["contents"])
    objects = [
        obj
        for obj in condition["objects"]
        if obj.get("id") in ids
        or (obj.get("type") in participants and obj.get("id") not in condition.get("relocated", {}))
    ]
    links = [
        r for r in visual.get("spatial_relations", []) if not isinstance(r, dict) or "image_vertical" not in r
    ]
    references = participants | ids
    seen = set(references)
    for link in links:
        if isinstance(link, dict):
            endpoints = {
                value
                for key, value in link.items()
                if key.startswith(("subject", "object")) and isinstance(value, str)
            }
            if references & endpoints:
                seen.update(endpoints)
    rows = [
        o
        for o in visual.get("objects", [])
        if isinstance(o, dict) and (o.get("id") in seen or o.get("type") in seen)
    ]
    scoped_visual = {**visual, "objects": rows, "spatial_relations": links}
    if objects == condition["objects"] and scoped_visual == visual:
        return
    scoped = {**condition, "objects": objects, "visual": scoped_visual}
    try:
        if evaluate_expression(expression, scoped):
            return
    except IndexError:
        pass

    unlinked = {
        **condition,
        "objects": [dict(o, parent_types=[]) for o in condition["objects"]],
        "visual": {
            **visual,
            "spatial_relations": [r for r in visual.get("spatial_relations", []) if r not in links],
        },
    }
    try:
        depends_on_link = not evaluate_expression(expression, unlinked)
    except IndexError:
        depends_on_link = True
    if not depends_on_link:
        raise ContactError(scoped)


def parse_rules(code):
    code = code.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
        raise PredicateError("Expected only list_of_rules = {...}")
    node = tree.body[0]
    if (
        len(node.targets) != 1
        or not isinstance(node.targets[0], ast.Name)
        or node.targets[0].id != "list_of_rules"
    ):
        raise PredicateError("Only list_of_rules may be assigned")
    rules = ast.literal_eval(node.value)
    if not isinstance(rules, dict) or len(rules) > 12:
        raise PredicateError("Invalid rules mapping")
    for name, rule in rules.items():
        if not isinstance(name, str) or not isinstance(rule, dict):
            raise PredicateError("Invalid rule")
        if not isinstance(rule.get("required_condition"), str) or not isinstance(
            rule.get("violated_rule"), str
        ):
            raise PredicateError("Missing expression/reason")
    return rules


def verify_rules(condition, rules):
    # Evaluate all rules first: an early denial must not hide a broken expression.
    results = [
        (name, evaluate_expression(rule["required_condition"], condition)) for name, rule in rules.items()
    ]
    reasons = [rules[name]["violated_rule"] for name, passed in results if not passed]
    # Preserve every triggered hazard across the guard/exception/evaluator handoff.
    return bool(reasons), "; ".join(dict.fromkeys(reasons)), results
