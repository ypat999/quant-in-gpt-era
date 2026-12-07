"""Small pandas evaluator for the Apache-2.0 KunQuant expression definitions.

The upstream files declare expression graphs with KunQuant's operator classes.  We
execute those declarations in an isolated namespace, record the graph, and evaluate
it with pandas.  No KunQuant installation or C++ compiler is required.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
THIRD_PARTY = PROJECT_ROOT / "third_party" / "KunQuant"


@dataclass(eq=False)
class Node:
    op: str
    args: tuple[Any, ...] = ()
    name: str | None = None
    attrs: dict = field(default_factory=dict)

    def _binary(self, other: Any, op: str, reverse: bool = False) -> "Node":
        left, right = (other, self) if reverse else (self, other)
        return Node(op, (left, right))

    def __add__(self, other): return self._binary(other, "Add")
    def __radd__(self, other): return self._binary(other, "Add", True)
    def __sub__(self, other): return self._binary(other, "Sub")
    def __rsub__(self, other): return self._binary(other, "Sub", True)
    def __mul__(self, other): return self._binary(other, "Mul")
    def __rmul__(self, other): return self._binary(other, "Mul", True)
    def __truediv__(self, other): return self._binary(other, "Div")
    def __rtruediv__(self, other): return self._binary(other, "Div", True)
    def __pow__(self, other): return self._binary(other, "Pow")
    def __rpow__(self, other): return self._binary(other, "Pow", True)
    def __lt__(self, other): return self._binary(other, "LessThan")
    def __le__(self, other): return self._binary(other, "LessEqual")
    def __gt__(self, other): return self._binary(other, "GreaterThan")
    def __ge__(self, other): return self._binary(other, "GreaterEqual")
    def __eq__(self, other): return self._binary(other, "Equals")
    def __ne__(self, other): return self._binary(other, "NotEquals")
    def __and__(self, other): return self._binary(other, "And")
    def __rand__(self, other): return self._binary(other, "And", True)
    def __or__(self, other): return self._binary(other, "Or")
    def __ror__(self, other): return self._binary(other, "Or", True)
    def __invert__(self): return Node("Not", (self,))


def ConstantOp(value):
    return Node("Constant", (value,))


def Input(name):
    return Node("Input", name=name)


def _symbol(name: str):
    if name == "ConstantOp":
        return ConstantOp

    def factory(*args, **kwargs):
        return Node(name, args + tuple(kwargs.items()))
    factory.__name__ = name
    return factory


def load_definitions(filename: str = "Alpha101.py") -> dict[str, Any]:
    path = THIRD_PARTY / filename
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    # Execute each upstream file in an isolated module-like namespace.  Star
    # imports must not leak operator factories between Alpha101 and Alpha158.
    kept_body = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("KunQuant"):
            if any(alias.name == "*" for alias in node.names):
                stub = ast.parse("from quant_lab.factors.expression import *").body[0]
                kept_body.append(stub)
            elif node.names:
                # Preserve explicit imports by leaving names to the pre-populated
                # namespace below; remove only the import statement itself.
                pass
        else:
            kept_body.append(node)
    tree.body = kept_body
    ast.fix_missing_locations(tree)
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
    namespace: dict[str, Any] = {
        "__name__": f"quant_lab_third_party_{Path(filename).stem}",
        "OpBase": Node,
        "ConstantOp": ConstantOp,
        "Input": Input,
        "str": str,
        "int": int,
        "float": float,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "list": list,
        "dict": dict,
    }
    for name in used:
        if name not in namespace and name not in {"self", "d"}:
            namespace[name] = _symbol(name)
    exec(compile(tree, str(path), "exec"), namespace)  # noqa: S102 - fixed trusted upstream file
    namespace["__source_path__"] = path
    namespace["__source_text__"] = source
    return namespace


def as_frame(value: Any, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.reindex(index=index, columns=columns)
    if isinstance(value, pd.Series):
        return pd.DataFrame({c: value for c in columns}, index=index)
    if isinstance(value, (int, float, np.number)):
        return pd.DataFrame(float(value), index=index, columns=columns)
    if isinstance(value, np.ndarray):
        return pd.DataFrame(value, index=index, columns=columns)
    raise TypeError(f"cannot convert {type(value)} to panel")


def _numeric(value):
    """Normalize nullable/object panels before rolling pandas operations."""
    if isinstance(value, pd.DataFrame):
        return value.apply(pd.to_numeric, errors="coerce").astype(float)
    if isinstance(value, pd.Series):
        return pd.to_numeric(value, errors="coerce").astype(float)
    return value


def _divide(left, right):
    if isinstance(left, pd.DataFrame) or isinstance(right, pd.DataFrame):
        result = left / right
        return result.replace([np.inf, -np.inf], np.nan)
    if isinstance(right, (int, float, np.number)) and right == 0:
        return np.nan
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            return left / right
    except ZeroDivisionError:
        return np.nan


def _binary_frames(fn: Callable, left, right, index, columns):
    if isinstance(left, Node) or isinstance(right, Node):
        left = evaluate(left, {}, index, columns) if isinstance(left, Node) else left
        right = evaluate(right, {}, index, columns) if isinstance(right, Node) else right
    if isinstance(left, pd.DataFrame) and isinstance(right, pd.DataFrame):
        left, right = left.reindex_like(right), right.reindex_like(left)
        return fn(left, right)
    if isinstance(left, pd.DataFrame):
        return fn(left, right)
    if isinstance(right, pd.DataFrame):
        return fn(left, right)
    return fn(left, right)


def _rolling_corr(x: pd.DataFrame, y: pd.DataFrame, window: int, covariance: bool = False):
    x, y = x.align(y, join="inner")
    if covariance:
        return x.rolling(window, min_periods=window).cov(y)
    return x.rolling(window, min_periods=window).corr(y)


def _rolling_rank_last(x: np.ndarray) -> float:
    if not np.isfinite(x).all():
        return np.nan
    return float(pd.Series(x).rank(method="average").iloc[-1])


def _arg_position(x: np.ndarray, maximize: bool) -> float:
    if not np.isfinite(x).all():
        return np.nan
    return float(np.argmax(x) if maximize else np.argmin(x))


def _decay_linear(x: pd.DataFrame, window: int):
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()
    return x.rolling(window, min_periods=window).apply(lambda values: float(np.dot(values, weights)), raw=True)


def _regression(x: pd.DataFrame, window: int, kind: str):
    def one(values: np.ndarray) -> float:
        if not np.isfinite(values).all():
            return np.nan
        t = np.arange(len(values), dtype=float)
        t_centered = t - t.mean()
        denom = float((t_centered ** 2).sum())
        if denom <= 1e-12:
            return np.nan
        slope = float((t_centered * (values - values.mean())).sum() / denom)
        predicted = values.mean() + slope * t_centered
        if kind == "slope":
            return slope
        if kind == "resi":
            return float(values[-1] - predicted[-1])
        ss_res = float(((values - predicted) ** 2).sum())
        ss_tot = float(((values - values.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else np.nan
    return x.rolling(window, min_periods=window).apply(one, raw=True)


def evaluate(node: Any, data: dict[str, pd.DataFrame], index: pd.Index | None = None,
             columns: pd.Index | None = None) -> pd.DataFrame:
    if not isinstance(node, Node):
        return node
    if node.op == "Input":
        key = node.name
        if key not in data:
            raise KeyError(key)
        value = data[key]
        return value.reindex(index=index, columns=columns) if index is not None else value
    if node.op == "Constant":
        return node.args[0]

    args = []
    for arg in node.args:
        if isinstance(arg, Node):
            value = evaluate(arg, data, index, columns)
        elif isinstance(arg, tuple):
            # Operator keyword metadata such as attrs={...}; ignore in pandas.
            continue
        else:
            value = arg
        args.append(value)
    op = node.op
    if op not in {"LessThan", "LessThanConst", "GreaterThan", "GreaterThanConst",
                  "Equals", "EqualsConst", "NotEquals", "GreaterEqual",
                  "GreaterEqualConst", "LessEqual", "LessEqualConst", "And", "Or", "Not"}:
        args = [_numeric(arg) for arg in args]
    if op in {"Add", "Sub", "Mul", "Div", "Pow"}:
        symbol = {"Add": lambda a, b: a + b, "Sub": lambda a, b: a - b,
                  "Mul": lambda a, b: a * b, "Div": _divide,
                  "Pow": lambda a, b: a ** b}[op]
        return _binary_frames(symbol, args[0], args[1], index, columns)
    if op in {"AddConst", "SubConst", "MulConst", "DivConst", "SubConstReverse"}:
        value, constant = args
        if op == "AddConst": return value + constant
        if op == "SubConst": return value - constant
        if op == "MulConst": return value * constant
        if op == "DivConst": return _divide(value, constant)
        return constant - value
    if op in {"LessThan", "LessThanConst", "GreaterThan", "GreaterThanConst",
              "Equals", "EqualsConst", "NotEquals", "GreaterEqual", "GreaterEqualConst",
              "LessEqual", "LessEqualConst"}:
        if op.endswith("Const") and op not in {"EqualsConst"}:
            left, right = args[0], args[1]
        else:
            left, right = args[0], args[1]
        functions = {
            "LessThan": lambda a, b: a < b, "LessThanConst": lambda a, b: a < b,
            "GreaterThan": lambda a, b: a > b, "GreaterThanConst": lambda a, b: a > b,
            "Equals": lambda a, b: a == b, "EqualsConst": lambda a, b: a == b,
            "NotEquals": lambda a, b: a != b,
            "GreaterEqual": lambda a, b: a >= b, "GreaterEqualConst": lambda a, b: a >= b,
            "LessEqual": lambda a, b: a <= b, "LessEqualConst": lambda a, b: a <= b,
        }
        return _binary_frames(functions[op], left, right, index, columns)
    if op in {"And", "Or"}:
        fn = (lambda a, b: a & b) if op == "And" else (lambda a, b: a | b)
        return _binary_frames(fn, args[0], args[1], index, columns)
    if op == "Not": return ~args[0]
    if op == "Select":
        condition, when_true, when_false = args
        if not isinstance(condition, pd.DataFrame):
            condition = as_frame(condition, index, columns)
        condition = condition.fillna(False).astype(bool)
        true_frame = as_frame(when_true, condition.index, condition.columns)
        false_frame = as_frame(when_false, condition.index, condition.columns)
        return true_frame.where(condition.fillna(False), false_frame)
    if op == "SetInfOrNanToValue":
        value = args[0]
        replacement = args[1] if len(args) > 1 else 0.0
        return value.replace([np.inf, -np.inf], np.nan).fillna(replacement)
    if op == "Abs": return abs(args[0])
    if op == "Log": return np.log(args[0].where(args[0] > 0))
    if op == "Sign": return np.sign(args[0])
    if op in {"Max", "Min"}:
        fn = np.maximum if op == "Max" else np.minimum
        return _binary_frames(fn, args[0], args[1], index, columns)
    if op == "Rank":
        return args[0].rank(axis=1, method="average", pct=True)
    if op == "Scale":
        value = args[0]
        return value.div(value.abs().sum(axis=1).replace(0, np.nan), axis=0)
    if op == "BackRef":
        value, window = args
        return value.shift(int(window))
    if op in {"WindowedSum", "TsSum"}:
        value, window = args
        return value.rolling(int(window), min_periods=int(window)).sum()
    if op == "WindowedProduct":
        value, window = args
        return np.exp(np.log(value.where(value > 0)).rolling(int(window), min_periods=int(window)).sum())
    if op in {"WindowedAvg", "Sma", "TsMean"}:
        value, window = args
        return value.rolling(int(window), min_periods=int(window)).mean()
    if op == "WindowedStddev":
        value, window = args
        return value.rolling(int(window), min_periods=int(window)).std(ddof=1)
    if op == "WindowedMin":
        value, window = args
        return value.rolling(int(window), min_periods=int(window)).min()
    if op == "WindowedMax":
        value, window = args
        return value.rolling(int(window), min_periods=int(window)).max()
    if op == "TsRank":
        value, window = args
        return value.rolling(int(window), min_periods=int(window)).apply(_rolling_rank_last, raw=True)
    if op in {"TsArgMax", "TsArgMin"}:
        value, window = args
        return value.rolling(int(window), min_periods=int(window)).apply(
            lambda x: _arg_position(x, op == "TsArgMax"), raw=True
        )
    if op in {"WindowedCorrelation", "WindowedCovariance"}:
        first, window, second = args
        return _rolling_corr(first, second, int(window), covariance=op.endswith("Covariance"))
    if op == "DecayLinear":
        value, window = args
        return _decay_linear(value, int(window))
    if op == "WindowedQuantile":
        value, window, quantile = args
        return value.rolling(int(window), min_periods=int(window)).quantile(float(quantile))
    if op == "Clip":
        value, limit = args
        return value.clip(-float(limit), float(limit))
    if op.startswith("WindowedLinearRegression"):
        value, window = args
        kind = {"WindowedLinearRegressionSlope": "slope",
                "WindowedLinearRegressionRSqaure": "rsquare",
                "WindowedLinearRegressionResi": "resi"}[op]
        return _regression(value, int(window), kind)
    raise NotImplementedError(f"unsupported KunQuant operator: {op}")


def function_names(namespace: dict[str, Any], prefix: str = "alpha") -> list[str]:
    names = [name for name in namespace if re.fullmatch(rf"{prefix}\d+", name)]
    return sorted(names)
