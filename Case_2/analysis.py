#!/usr/bin/env python3
"""
Восстановление процесса закупки по журналу событий (Кейс 2).

Запуск:   python3 analysis.py [путь/к/students.csv] [папка_результатов]
Нужно:    Python 3.9+, pandas. Для картинки схемы - Graphviz (команда `dot`).

Что делает скрипт
  1. Читает журнал, упорядочивает события внутри экземпляра по ЧИСЛОВОМУ EventIndex.
  2. Проверяет целостность журнала (порядок, время, дубли, рабочий календарь).
  3. Строит варианты (полные маршруты) -> variants.csv
  4. Строит пары непосредственно следующих активностей -> student_transitions.csv
     и то же с частотами -> transitions_with_counts.csv
  5. Проверяет условия развилок (Amount, Result, номер прохода) -> checks.json
  6. Сравнивает граф непосредственных переходов с логом (что он допускает сверх наблюдаемого).
  7. Считает время ожидания между действиями в рабочих часах -> timing.csv
  8. Рисует схему процесса -> process_schema.dot / .png / .svg (если есть Graphviz).
"""
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("students.csv")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 1. загрузка
df = pd.read_csv(SRC, encoding="utf-8-sig", dtype=str)
df["EventIndex"] = df["EventIndex"].astype(int)          # числовой, не лексикографический порядок
df["Amount"] = df["Amount"].astype(float)
df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.tz_localize(None)  # всё в UTC+03:00
df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)
grp = df.groupby("ProcessInstanceId")
N = grp.ngroups

# ---------------------------------------------------------------- 2. проверка журнала
human = df[df.EventType == "task_completed"].Timestamp
checks = {
    "events": int(len(df)),
    "instances": int(N),
    "event_index_contiguous": bool(grp.EventIndex.apply(lambda s: list(s) == list(range(1, len(s) + 1))).all()),
    "time_non_decreasing": bool(grp.Timestamp.apply(lambda s: s.is_monotonic_increasing).all()),
    "duplicate_event_ids": int(df.EventId.duplicated().sum()),
    "duplicate_task_ids": int(df.TaskId.dropna().duplicated().sum()),
    "template_versions": df.TemplateVersion.value_counts().to_dict(),
    "human_events_outside_work_calendar": int(
        ((human.dt.weekday > 4) | (human.dt.hour < 9) | (human.dt.hour >= 18)).sum()),
    "amount_constant_within_instance": bool((grp.Amount.nunique() == 1).all()),
}

# ---------------------------------------------------------------- 3. варианты
routes = grp.ActivityName.apply(lambda s: " > ".join(s))
vc = routes.value_counts().rename_axis("Route").reset_index(name="NumberOfCases")
vc = vc.sort_values(["NumberOfCases", "Route"], ascending=[False, True]).reset_index(drop=True)
vc.insert(0, "Variant", [f"Variant_{i + 1}" for i in range(len(vc))])
vc["Share"] = (vc.NumberOfCases / N).round(3)
vc.to_csv(OUT / "variants.csv", index=False, encoding="utf-8")
assert vc.NumberOfCases.sum() == N

# ---------------------------------------------------------------- 4. переходы
ORDER = ["Регистрация заявки", "Первичная проверка", "Согласование руководителем", "Доработка заявки",
         "Проверка бюджета", "Дополнительное согласование", "Исполнение закупки",
         "Заявка выполнена", "Заявка отклонена", "Заявка отменена"]
pair_cnt = Counter()
for _, g in grp:
    a = g.ActivityName.tolist()
    pair_cnt.update(zip(a, a[1:]))
pairs = sorted(pair_cnt, key=lambda p: (ORDER.index(p[0]), ORDER.index(p[1])))
pd.DataFrame(pairs, columns=["SourceActivity", "TargetActivity"]).to_csv(
    OUT / "student_transitions.csv", index=False, encoding="utf-8")
pd.DataFrame([(s, t, pair_cnt[(s, t)]) for s, t in pairs],
             columns=["SourceActivity", "TargetActivity", "Count"]).to_csv(
    OUT / "transitions_with_counts.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------- 5. условия развилок
case = pd.DataFrame({"route": routes, "amount": grp.Amount.first()})
case["reworks"] = case.route.str.count("Доработка заявки")
case["extra"] = case.route.str.contains("Дополнительное согласование")
case["budget"] = case.route.str.contains("Проверка бюджета")
b = case[case.budget]
below, above = b[~b.extra].amount, b[b.extra].amount
checks["extra_approval"] = {
    "cases_reaching_budget_check": int(len(b)),
    "extra_approval_cases": int(b.extra.sum()),
    "max_amount_without_extra": float(below.max()),
    "min_amount_with_extra": float(above.min()),
    "rule_amount_ge_150000_exact": bool(((b.amount >= 150000) == b.extra).all()),
}
mg = df[df.ActivityName == "Согласование руководителем"].copy()
mg["pass_no"] = mg.groupby("ProcessInstanceId").cumcount() + 1
pc = df[df.ActivityName == "Первичная проверка"].copy()
pc["pass_no"] = pc.groupby("ProcessInstanceId").cumcount() + 1
checks["manager_result_by_pass"] = {int(k): v for k, v in
                                    pd.crosstab(mg.pass_no, mg.Result).to_dict("index").items()}
checks["primary_check_result_by_pass"] = {int(k): v for k, v in
                                          pd.crosstab(pc.pass_no, pc.Result).to_dict("index").items()}
checks["reworks_per_case"] = {int(k): int(v) for k, v in case.reworks.value_counts().sort_index().items()}
checks["roles"] = df.groupby("ActivityName").Role.agg(lambda s: sorted(set(s))).to_dict()


def chi2_2x2(a, b_, c, d):
    """хи-квадрат для таблицы 2x2 без поправки; p через erfc (df=1)"""
    n = a + b_ + c + d
    den = (a + b_) * (c + d) * (a + c) * (b_ + d)
    chi = n * (a * d - b_ * c) ** 2 / den if den else 0.0
    return chi, math.erfc(math.sqrt(chi / 2))


first = mg[mg.pass_no == 1].copy()
first["big"] = first.Amount >= 150000
tab = pd.crosstab(first.big, first.Result == "return")
chi, p = chi2_2x2(int(tab.loc[False, False]), int(tab.loc[False, True]),
                  int(tab.loc[True, False]), int(tab.loc[True, True]))
checks["return_vs_amount_first_manager_pass"] = {
    "return_rate_amount_lt_150000": round(float(first[~first.big].Result.eq("return").mean()), 3),
    "return_rate_amount_ge_150000": round(float(first[first.big].Result.eq("return").mean()), 3),
    "chi2": round(chi, 2), "p_value": round(p, 4)}

# ---------------------------------------------------------------- 6. граф переходов vs журнал
succ = {}
for s, t in pairs:
    succ.setdefault(s, []).append(t)
END = {"Заявка выполнена", "Заявка отклонена", "Заявка отменена"}


def enumerate_paths(max_reworks):
    """все маршруты, допускаемые графом непосредственных переходов, не более max_reworks доработок"""
    res, stack = [], [("Регистрация заявки",)]
    while stack:
        path = stack.pop()
        last = path[-1]
        if last in END:
            res.append(" > ".join(path))
            continue
        for nxt in succ[last]:
            if nxt == "Доработка заявки" and path.count("Доработка заявки") >= max_reworks:
                continue
            stack.append(path + (nxt,))
    return res


observed = set(vc.Route)
allowed = set(enumerate_paths(2))
checks["graph_overgeneration"] = {
    "observed_variants": len(observed),
    "paths_allowed_by_pair_graph_up_to_2_reworks": len(allowed),
    "observed_inside_allowed": bool(observed <= allowed),
    "never_observed_but_allowed": len(allowed - observed),
}


# уточнённая модель: граф + контекст (номер прохода, сумма) - порождает ровно наблюдаемое
def refined_paths():
    out = []
    for big in (False, True):
        out.append(("Регистрация заявки", "Первичная проверка", "Заявка отклонена"))
        for r in range(3):                        # число доработок: 0, 1, 2
            base = ["Регистрация заявки", "Первичная проверка", "Согласование руководителем"]
            for _ in range(r):
                base += ["Доработка заявки", "Первичная проверка", "Согласование руководителем"]
            if r == 0:                            # отказ/отмена руководителем - только при первом проходе
                out.append(tuple(base + ["Заявка отменена"]))
                out.append(tuple(base + ["Заявка отклонена"]))
            tail = ["Проверка бюджета"] + (["Дополнительное согласование"] if big else []) + \
                   ["Исполнение закупки", "Заявка выполнена"]
            out.append(tuple(base + tail))
    return {" > ".join(p) for p in out}


ref = refined_paths()
checks["refined_model"] = {
    "paths_generated": len(ref),
    "observed_variants_covered": len(observed & ref),
    "generated_not_observed": sorted(ref - observed),
}

# ---------------------------------------------------------------- 7. время в рабочих часах
def work_hours(a, b):
    total, day = 0.0, a.normalize()
    while day <= b:
        if day.weekday() < 5:
            s, e = max(a, day + timedelta(hours=9)), min(b, day + timedelta(hours=18))
            if e > s:
                total += (e - s).total_seconds() / 3600
        day += timedelta(days=1)
    return total


rows = []
for pid, g in grp:
    acts, ts = g.ActivityName.tolist(), g.Timestamp.tolist()
    for i in range(1, len(acts)):
        rows.append((acts[i - 1], acts[i], work_hours(ts[i - 1], ts[i]),
                     (ts[i] - ts[i - 1]).total_seconds() / 3600))
tm = pd.DataFrame(rows, columns=["Source", "Target", "work_h", "calendar_h"])
timing = tm.groupby(["Source", "Target"]).agg(
    Count=("work_h", "size"), MedianWorkHours=("work_h", "median"),
    P90WorkHours=("work_h", lambda s: s.quantile(0.9)), MedianCalendarHours=("calendar_h", "median")).round(2)
timing = timing.reset_index()
timing.to_csv(OUT / "timing.csv", index=False, encoding="utf-8")
cyc = grp.Timestamp.agg(lambda s: work_hours(s.iloc[0], s.iloc[-1]))
case["cycle_work_h"] = cyc
case["end"] = grp.ActivityName.last()
checks["cycle_time_work_hours_median_by_end"] = case.groupby("end").cycle_work_h.median().round(1).to_dict()
checks["cycle_time_work_hours_median_completed_by_reworks"] = (
    case[case.end == "Заявка выполнена"].groupby("reworks").cycle_work_h.median().round(1).to_dict())
checks["cycle_time_work_hours_median_completed_by_extra"] = (
    case[case.end == "Заявка выполнена"].groupby("extra").cycle_work_h.median().round(1)
    .rename({False: "no_extra", True: "extra"}).to_dict())

# ---------------------------------------------------------------- 8. схема (Graphviz)
cnt = lambda s, t: pair_cnt[(s, t)]
m1 = mg.groupby("Result").size().to_dict()
dot = f'''digraph P {{
  rankdir=TB; nodesep=0.6; ranksep=0.6; splines=true; newrank=true;
  fontname="DejaVu Sans"; labelloc=t; label="Восстановленная схема процесса закупки (1000 экземпляров)\\n"; fontsize=18;
  node [fontname="DejaVu Sans", fontsize=12, shape=box, style="rounded,filled", fillcolor="#E8EEF9", color="#3A5BA0", margin="0.18,0.10"];
  edge [fontname="DejaVu Sans", fontsize=10, color="#333333", arrowsize=0.8];

  start [shape=circle, label="", width=0.28, fillcolor="#2E8B57", color="#2E8B57"];
  reg   [label="Регистрация заявки\\n(система)  1000"];
  prim  [label="Первичная проверка\\n(специалист)  1174 выполнения"];
  mgr   [label="Согласование руководителем\\n(руководитель)  1129"];
  rew   [label="Доработка заявки\\n(заявитель)  174", fillcolor="#FFF1CC", color="#B8860B"];
  bud   [label="Проверка бюджета\\n(финансы)  911"];
  ext   [label="Дополнительное согласование\\n(директор)  209", fillcolor="#FDE7D3", color="#C2611B"];
  exe   [label="Исполнение закупки\\n(закупки)  911"];
  ok    [label="Заявка выполнена\\n911  (91,1 %)", fillcolor="#D5F0DC", color="#2E8B57", penwidth=2];
  rej   [label="Заявка отклонена\\n63  (6,3 %)", fillcolor="#F7D4D4", color="#B22222", penwidth=2];
  can   [label="Заявка отменена\\n26  (2,6 %)", fillcolor="#F7D4D4", color="#B22222", penwidth=2];

  g1 [shape=diamond, label="X", width=0.45, height=0.45, fixedsize=true, fillcolor="#FFFFFF", color="#555555", margin=0];
  g2 [shape=diamond, label="X", width=0.45, height=0.45, fixedsize=true, fillcolor="#FFFFFF", color="#555555", margin=0];
  g3 [shape=diamond, label="X", width=0.45, height=0.45, fixedsize=true, fillcolor="#FFFFFF", color="#555555", margin=0];

  start -> reg;  reg -> prim [label=" {cnt("Регистрация заявки", "Первичная проверка")}"];
  prim -> g1;
  g1 -> mgr [label=" accept  {cnt("Первичная проверка", "Согласование руководителем")}"];
  g1 -> rej [label=" reject  {cnt("Первичная проверка", "Заявка отклонена")}\\n(только 1-й проход)", color="#B22222", fontcolor="#B22222"];
  mgr -> g2;
  g2 -> bud [label=" accept  {m1.get("accept", 0)}"];
  g2 -> rew [label=" return  {m1.get("return", 0)}", color="#B8860B", fontcolor="#B8860B", penwidth=2];
  g2 -> can [label=" cancel  {m1.get("cancel", 0)}\\n(только 1-й проход)", color="#B22222", fontcolor="#B22222"];
  g2 -> rej [label=" reject  {m1.get("reject", 0)}\\n(только 1-й проход)", color="#B22222", fontcolor="#B22222"];
  rew -> prim [label=" возврат (макс. 2 раза)", color="#B8860B", fontcolor="#B8860B", penwidth=2, constraint=false];
  bud -> g3;
  g3 -> ext [label=" Amount ≥ 150 000\\n{cnt("Проверка бюджета", "Дополнительное согласование")}", color="#C2611B", fontcolor="#C2611B"];
  g3 -> exe [label=" Amount < 150 000\\n{cnt("Проверка бюджета", "Исполнение закупки")}"];
  ext -> exe [label=" {cnt("Дополнительное согласование", "Исполнение закупки")}"];
  exe -> ok  [label=" {cnt("Исполнение закупки", "Заявка выполнена")}"];

  {{ rank=same; mgr; rew }}
  {{ rank=same; g3; }}
  {{ rank=same; ext; exe; }}

  legend [shape=plaintext, style="", fontsize=10, label=<
    <TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4" COLOR="#999999">
      <TR><TD COLSPAN="2" ALIGN="LEFT"><B>Легенда</B></TD></TR>
      <TR><TD BGCOLOR="#E8EEF9">   </TD><TD ALIGN="LEFT">действие человека (роль, число выполнений)</TD></TR>
      <TR><TD BGCOLOR="#FFF1CC">   </TD><TD ALIGN="LEFT">действие возврата (петля)</TD></TR>
      <TR><TD BGCOLOR="#FDE7D3">   </TD><TD ALIGN="LEFT">необязательное действие (условие: Amount ≥ 150 000)</TD></TR>
      <TR><TD BGCOLOR="#D5F0DC">   </TD><TD ALIGN="LEFT">успешное окончание</TD></TR>
      <TR><TD BGCOLOR="#F7D4D4">   </TD><TD ALIGN="LEFT">неуспешное окончание</TD></TR>
      <TR><TD>X</TD><TD ALIGN="LEFT">исключающий выбор по Result (accept/return/cancel/reject)</TD></TR>
      <TR><TD>●</TD><TD ALIGN="LEFT">начало; числа на стрелках - количество переходов</TD></TR>
    </TABLE>>];
  legend -> ok [style=invis];
}}
'''
(OUT / "process_schema.dot").write_text(dot, encoding="utf-8")
if shutil.which("dot"):
    for fmt in ("png", "svg"):
        cmd = ["dot", f"-T{fmt}", "-Gdpi=170", str(OUT / "process_schema.dot"), "-o", str(OUT / f"process_schema.{fmt}")]
        subprocess.run(cmd, check=True)
else:
    print("Graphviz (dot) не найден: схема не нарисована, но process_schema.dot создан")

(OUT / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(json.dumps(checks, ensure_ascii=False, indent=2, default=str))
print("Готово ->", OUT.resolve())
