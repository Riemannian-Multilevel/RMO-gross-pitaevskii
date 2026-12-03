#!/usr/bin/env python3
"""Print a --simple-table log of main_coarse in execution order.

The table has one row per finished step. A coarse step is finished after all steps on the coarser levels,
so its row ("*" in the column coarse) follows the rows of the descent that produced it. This script puts
the decision in front of the descent and indents by level:

    L11 it   3  condition holds (0.999)  descend
      L10 it   1  condition holds (0.999)  descend
        L 9 it   1  gradient step                    res 2.7642e-01 ...
      L10 it   1  * coarse step                      res 5.1322e-03 ...
    L11 it   3  * coarse step                        res 1.3130e-03 ...

Events
    start                  starting value of a cycle (rows with iter 0, if the log has them)
    condition holds (r)    coarse condition fulfilled, r = grad_restr_norm / grad_norm; the coarser level
                           is entered. Inferred from the rows of the coarser levels that follow.
    condition fails (r)    coarse condition evaluated and not fulfilled; a gradient step follows. The
                           failed test is named from the column cond, or for older logs without it,
                           from --kappa and --eps.
    * coarse step          result of the descent above it
    - coarse discarded     the descent above gave no usable direction; this row is the gradient step taken
    gradient step          coarse condition not evaluated

Requirements: the columns iter and level, and the rows of all levels in one table in the order they were
written (--simple-table). Other columns are used if present. A log of the finest level only is printed
without the descents.

    python3 cycle_trace.py runs/latest/rep1/ml_mass_adj2_b1000_l11_depth4_optical_lattice.org
    python3 cycle_trace.py log.org --max-level-rows 2 --kappa 0.5 --eps 2e-8
"""
import argparse
import os
import sys


def load(path):
    """Rows of the org table as dicts (cells as strings)."""
    header, rows = None, []
    with open(path) as f:
        for number, line in enumerate(f, start=1):
            line = line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if header is None:
                header = cells
                continue
            if cells == header:      # the header repeated
                continue
            if len(cells) != len(header):
                sys.exit(f"error: {path}:{number}: {len(cells)} cells, the header has {len(header)}")
            rows.append(dict(zip(header, cells)))

    if header is None or not rows:
        sys.exit(f"error: no table rows in {path}")
    missing = [c for c in ("iter", "level") if c not in header]
    if missing:
        sys.exit(f"error: {path}: no column {', '.join(missing)}")
    for row in rows:
        try:
            row["_level"], row["_iter"] = int(row["level"]), int(row["iter"])
        except ValueError:
            sys.exit(f"error: {path}: iter and level must be integers, got {row['iter']!r}, {row['level']!r} "
                     "(a file with several tables is not supported)")
    return rows


def build(rows):
    """Tree in file order: every row gets as children the rows of coarser levels directly above it. For a
    coarse step ("*", "-") these are the steps of its descent."""
    pending = []
    for row in rows:
        node = {"row": row, "level": row["_level"], "children": []}
        while pending and pending[-1]["level"] < node["level"]:
            node["children"].insert(0, pending.pop())
        pending.append(node)
    return pending


def number(row, column):
    try:
        return float(row[column])
    except (KeyError, ValueError):
        return None


FAILED_TEST = {"<kappa": "< kappa", "<eps": "grad_norm <= eps"}   # cells of the column cond


def condition(row):
    """The coarse condition before the step of this row: None if it was not evaluated, else (r, text,
    failed) with r = grad_restr_norm / grad_norm, its text " (0.476)", and the test that failed according
    to the column cond ("" if the condition holds). Older logs have no column cond and write zero norms
    where the condition is not evaluated."""
    norm, restr = number(row, "grad_norm"), number(row, "grad_restr_norm")
    r = restr / norm if norm and restr is not None else None
    text = f" ({r:.3f})" if r is not None else ""
    if "cond" in row:
        if row["cond"] == "":
            return None
        return r, text, FAILED_TEST.get(row["cond"], "")
    return (r, text, "") if r is not None else None


def failed_test(row, r, kappa, eps):
    """Which test of the coarse condition failed, if --kappa and --eps tell (logs without the column cond)."""
    reasons = []
    if kappa is not None and r < kappa:
        reasons.append(f"< kappa = {kappa:g}")
    if eps is not None and number(row, "grad_norm") <= eps:
        reasons.append(f"grad_norm <= eps = {eps:g}")
    return ", ".join(reasons)


def numbers(row):
    """The numeric columns shown with every step, as far as the log has them."""
    shown = (("res", "residual"), ("step", "step"), ("t", "elapsed"))
    return "  ".join(f"{label} {row[column]}" for label, column in shown if column in row)


def is_plain(node):
    """A gradient step without a coarse condition: rows of this kind are shortened by --max-level-rows."""
    row = node["row"]
    return not node["children"] and row.get("coarse", "") == "" and row["_iter"] != 0 \
        and condition(row) is None


def emit(nodes, depth_of, width, a, out):
    run = 0   # length of the current run of plain gradient steps
    for i, node in enumerate(nodes):
        row, level = node["row"], node["level"]
        indent = "  " * depth_of[level]
        head = f"{indent}L{level:>2} it {row['_iter']:>3}  "
        cond = condition(row)
        marker = row.get("coarse", "")

        # Shorten long runs of plain steps (coarsest level): the first max_level_rows and the last
        run = run + 1 if is_plain(node) else 0
        if a.max_level_rows and run > a.max_level_rows:
            if i + 1 < len(nodes) and is_plain(nodes[i + 1]):
                continue
            hidden = run - a.max_level_rows - 1
            if hidden > 0:
                print(f"{indent}       ... {hidden} more", file=out)

        if node["children"]:
            print(f"{head}condition holds{cond[1] if cond else ''}  descend", file=out)
            emit(node["children"], depth_of, width, a, out)
            if marker == "*":
                # Logs written before the marker "-": a stalled line search left a "*" row with step 0
                event = "* coarse step" if number(row, "step") != 0 else "* coarse step, line search stalled"
            elif marker == "-":
                event = "- coarse discarded, gradient step"
            else:
                event = "coarse discarded (not marked in this log), gradient step"
        elif row["_iter"] == 0:
            event = "start"
        elif marker == "-":
            event = "- coarse discarded, gradient step"
        elif marker == "*":
            event = "* coarse step"               # log without the rows of the coarser levels
        elif cond is not None and row.get("cond") == "ok":
            event = f"condition holds{cond[1]} (descent not in this log), gradient step"
        elif cond is not None:
            r, text, failed = cond
            if not failed and "cond" not in row and r is not None:
                failed = failed_test(row, r, a.kappa, a.eps)
            event = f"condition fails{text}{': ' + failed if failed else ''}, gradient step"
        else:
            event = "gradient step"
        print(f"{head + event + '  ':<{width}}{numbers(row)}".rstrip(), file=out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", help="--simple-table log (.org)")
    p.add_argument("--max-level-rows", type=int, default=0,
                   help="print at most this many consecutive plain gradient steps, plus the last (0: all)")
    p.add_argument("--kappa", type=float, help="--kappa of the run: names the failed test of a condition")
    p.add_argument("--eps", type=float, help="--eps of the run: names the failed test of a condition")
    a = p.parse_args()

    rows = load(a.log)
    levels = sorted({row["_level"] for row in rows}, reverse=True)
    depth_of = {level: depth for depth, level in enumerate(levels)}   # levels need not be consecutive
    width = 2 * len(levels) + 62 + (24 if a.kappa is not None or a.eps is not None else 0)

    roots = build(rows)
    emit(roots, depth_of, width, a, sys.stdout)

    # Rows of coarser levels without the step that closes their descent
    if any(node["level"] != levels[0] for node in roots):
        print("note: the log ends inside a descent (run still in progress, or truncated)", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:       # e.g. piped into head: no message when stdout is flushed at exit
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
