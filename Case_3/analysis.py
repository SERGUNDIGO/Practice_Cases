#!/usr/bin/env python3
"""Кейс 3: генерация продуктовых гипотез по данным сервиса VPN-подписок.

Запуск:
    python3 analysis.py <папка_с_csv> <папка_результатов> [--logs] [--paid-statuses paid,success]

Файлы БД лежат без строки заголовков, разделитель ';' (схема описана в SCHEMA).
Скрипт считает только агрегаты и не записывает в результаты почты, пароли и токены.
Каждый блок гипотезы пропускается, если нужных ему файлов нет.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCHEMA = {
    "users": "id name email password is_verified created_at updated_at deleted_at logout_at trial_used_at remna_id "
             "remna_short_id referrer_user_id referal_balance role referral_config_id dashamail_id segment_id "
             "ga4_client_id is_was_guest beta_tester appmetrica_device_id appmetrica_profile_id",
    "devices": "id user_id device_identifier device_name client_type os last_seen in_sub brand fcm_push_token "
               "hms_push_token push_tokens_updated_at",
    "sessions": "id user_id device_id created_at last_accessed_at revoked_at ip_address user_agent expired_at",
    "orders": "id user_id product_id amount status created_at updated_at pre_payment trial period_id provider_id",
    "subscribe": "id user_id product_id expired_time created_at order_id disabled_at next_product_id pre_payment "
                 "pre_payment_notification next_period_id",
    "transactions": "id order_id amount payment_link status raw_response_payment created_at updated_at",
    "external_accounts": "id account_id service_name user_id created_at raw_info",
    "adv_view_history": "id user_id created_at",
    "user_blocks": "id user_id block_start block_end block_reason type",
    "referral_code_used": "id referal_user_id referer_user_id created_at",
    "referral_history": "id referrer_id referal_id transaction_id accrual percentage created_at",
    "task_history": "id name stage_msg error_msg created_at",
    "user_connection_logs": "id user_id node_id subscribe_id created_at",
    "product": "id name gradient_color limit_id image_url tap_url created_at amount currency",
}
SCHEMA = {k: v.split() for k, v in SCHEMA.items()}
NA = ["", "\\N", "NULL", "null"]
FREE_PRODUCT_ID = "1"  # Basic (бесплатный тариф)
LIMITS = {"ip": 5, "ga4": 10, "email_alias": 10}  # для слабых признаков порог строже
MAX_GROUP = 30         # ключ, общий для большего числа аккаунтов, считаем «общим» и не используем

OUT = "out"
DATA = "."
CHECKS = {}


def log(*a):
    print(*a, flush=True)


def path_of(name):
    return os.path.join(DATA, name + ".csv")


def load(name, usecols=None, **kw):
    p = path_of(name)
    if not os.path.exists(p):
        log(f"  [пропуск] нет файла {name}.csv")
        return None
    cols = SCHEMA[name]
    df = pd.read_csv(p, sep=";", header=None, names=cols, usecols=usecols, dtype=str, quotechar='"',
                     na_values=NA, keep_default_na=False, on_bad_lines="skip", **kw)
    log(f"  {name}: {len(df):,} строк")
    return df


def to_dt(s):
    try:
        return pd.to_datetime(s, format="ISO8601", errors="coerce")
    except (ValueError, TypeError):
        return pd.to_datetime(s, errors="coerce")


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8-sig")


def fig_save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130)
    plt.close()


def q(s, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    s = pd.Series(s).dropna()
    if s.empty:
        return {}
    return {f"p{int(x * 100)}": round(float(s.quantile(x)), 2) for x in qs}


# --------------------------------------------------------------------------- union-find
class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        r = x
        while self.p[r] != r:
            r = self.p[r]
        while self.p[x] != r:
            self.p[x], x = r, self.p[x]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def norm_email(e):
    if not isinstance(e, str) or "@" not in e:
        return None
    local, dom = e.lower().strip().rsplit("@", 1)
    local = local.split("+", 1)[0]
    if dom in ("gmail.com", "googlemail.com"):
        local = local.replace(".", "")
        dom = "gmail.com"
    return f"{local}@{dom}"


# --------------------------------------------------------------------------- общие данные
def prepare_purchases(users, orders, paid_statuses, tz_shift="auto"):
    """Возвращает таблицу пользователей с первой триальной и первой «настоящей» оплатой.

    В выгрузке users.created_at и orders.created_at записаны в разных часовых поясах
    (оплата триала оказывается раньше регистрации на ~3 часа). Сдвиг оценивается по
    медиане (оплата триала - регистрация) и применяется к датам из users."""
    o = orders.copy()
    o["created_at"] = to_dt(o["created_at"])
    o["amount"] = pd.to_numeric(o["amount"], errors="coerce")
    o["is_trial"] = o["trial"].str.lower().isin(["t", "true", "1"])
    sc = o["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="orders")
    save(sc, "orders_status_counts.csv")
    if paid_statuses is None:
        rx = re.compile(r"(?<!un)(paid|success|complet|confirm|succeed)", re.I)
        paid_statuses = [s for s in sc["status"].dropna() if rx.search(s)]
    log("  статусы оплаченных заказов:", paid_statuses, "(если неверно — параметр --paid-statuses)")
    CHECKS["paid_statuses"] = paid_statuses
    paid = o[o["status"].isin(paid_statuses)]
    trial = paid[paid["is_trial"]]
    real = paid[(~paid["is_trial"]) & (paid["amount"].fillna(0) > 0) & (paid["product_id"] != FREE_PRODUCT_ID)]
    u = users[["id", "created_at", "trial_used_at"]].copy()
    u["created_at"] = to_dt(u["created_at"])
    u["trial_used_at"] = to_dt(u["trial_used_at"])
    u = u.set_index("id")
    u["first_trial"] = trial.groupby("user_id")["created_at"].min()
    u["first_real"] = real.groupby("user_id")["created_at"].min()
    delta_h = ((u["first_trial"] - u["created_at"]).dt.total_seconds() / 3600).dropna()
    delta_h = delta_h[(delta_h > -12) & (delta_h < 12)]
    med = float(delta_h.median()) if len(delta_h) else 0.0
    if str(tz_shift) == "auto":
        shift = float(round(med)) if abs(med) >= 1 else 0.0  # users.* = users.* + med, чтобы разница стала ~0
    else:
        shift = float(tz_shift)
    CHECKS["users_tz_shift_hours"] = shift
    CHECKS["median_trial_minus_registration_hours_before_shift"] = round(med, 2)
    log(f"  сдвиг времени users -> orders: {shift:+.0f} ч (медиана оплата триала - регистрация = {med:.2f} ч)")
    if shift:
        u["created_at"] = u["created_at"] + pd.Timedelta(hours=shift)
        u["trial_used_at"] = u["trial_used_at"] + pd.Timedelta(hours=shift)
    u["n_real"] = real.groupby("user_id").size()
    first = real.sort_values("created_at").groupby("user_id").first()
    u["first_product"] = first["product_id"]
    u["first_period"] = first["period_id"]
    u["first_provider"] = first["provider_id"]
    u["n_real"] = u["n_real"].fillna(0).astype(int)
    return u, real


# --------------------------------------------------------------------------- гипотеза 2: путь покупки
def h_conversion(u, devices):
    log("Гипотеза: путь free → триал → покупка")
    c = CHECKS.setdefault("conversion", {})
    c["users_total"] = int(len(u))
    c["users_with_trial_used_at"] = int(u["trial_used_at"].notna().sum())
    c["users_trial_paid_order"] = int(u["first_trial"].notna().sum())
    buyers = u[u["first_real"].notna()]
    c["buyers_total"] = int(len(buyers))
    if len(buyers) == 0:
        log("  нет покупателей — проверьте статусы оплаты")
        return
    had_trial_before = buyers["first_trial"].notna() & (buyers["first_trial"] <= buyers["first_real"])
    trial_after = buyers["first_trial"].notna() & (buyers["first_trial"] > buyers["first_real"])
    c["buyers_after_trial"] = int(had_trial_before.sum())
    c["buyers_without_trial"] = int((buyers["first_trial"].isna()).sum())
    c["buyers_trial_only_after_purchase"] = int(trial_after.sum())
    c["share_buyers_without_trial"] = round(float(buyers["first_trial"].isna().mean()), 4)
    trial_users = u[u["first_trial"].notna()]
    conv = (trial_users["first_real"].notna() & (trial_users["first_real"] >= trial_users["first_trial"]))
    c["trial_to_purchase_conversion"] = round(float(conv.mean()), 4) if len(trial_users) else None
    d_reg = (buyers["first_real"] - buyers["created_at"]).dt.total_seconds() / 86400
    d_trial = (trial_users["first_real"] - trial_users["first_trial"]).dt.total_seconds() / 86400
    d_reg_trial = (trial_users["first_trial"] - trial_users["created_at"]).dt.total_seconds() / 86400
    c["days_registration_to_purchase"] = q(d_reg)
    c["days_registration_to_trial"] = q(d_reg_trial)
    c["days_trial_to_purchase"] = q(d_trial[d_trial >= 0])
    c["repeat_buyers_share"] = round(float((buyers["n_real"] >= 2).mean()), 4)
    bins = [-1e9, 0.0416, 1, 3, 7, 14, 30, 90, 1e9]
    labels = ["<1ч", "до 1 дня", "1–3 дня", "3–7", "7–14", "14–30", "30–90", ">90 дней"]
    dist = pd.cut(d_reg, bins=bins, labels=labels).value_counts().reindex(labels).rename_axis("bucket")
    save(dist.reset_index(name="buyers"), "days_to_purchase_buckets.csv")
    for col in ("first_product", "first_period", "first_provider"):
        save(buyers[col].value_counts().rename_axis(col).reset_index(name="buyers"), f"first_{col[6:]}.csv")
    # когортная конверсия
    u2 = u.copy()
    u2["cohort"] = u2["created_at"].dt.to_period("M").astype(str)
    coh = u2.groupby("cohort").agg(registered=("created_at", "size"),
                                   trial=("first_trial", lambda s: s.notna().sum()),
                                   bought=("first_real", lambda s: s.notna().sum()))
    coh["buy_rate_%"] = (coh["bought"] / coh["registered"] * 100).round(2)
    coh["trial_rate_%"] = (coh["trial"] / coh["registered"] * 100).round(2)
    save(coh.reset_index(), "cohorts_conversion.csv")
    # доля конверсий триала ровно через срок триала (автопродление)
    dh = d_trial * 24
    ok = dh[dh >= 0]
    if len(ok):
        c["trial_purchases_total"] = int(len(ok))
        c["trial_purchases_at_72h_plus_minus_1h_%"] = round(float(((ok >= 71) & (ok <= 73)).mean() * 100), 2)
        c["trial_purchases_within_30min_after_trial_%"] = round(float((ok < 1).mean() * 100), 2)
    # платформа (первое устройство пользователя)
    if devices is not None:
        d1 = devices.dropna(subset=["user_id"]).drop_duplicates("user_id").set_index("user_id")
        osl = d1["os"].fillna("").str.lower()
        br = d1["brand"].fillna("").str.lower()
        fam = np.where(br.str.contains("huawei|honor"), "huawei",
                       np.where(osl.str.contains("android"), "android",
                                np.where(osl.str.contains("ios|iphone|ipados|mac"), "apple",
                                         np.where(osl.str.contains("windows"), "windows", "другое/пусто"))))
        d1["platform"] = d1["client_type"].fillna("?") + "/" + pd.Series(fam, index=d1.index)
        u2["platform"] = d1["platform"]
        has_dev = u2["platform"].notna()
        c["users_with_device"] = int(has_dev.sum())
        c["users_without_device"] = int((~has_dev).sum())
        c["buy_rate_users_with_device_%"] = round(float(u2.loc[has_dev, "first_real"].notna().mean() * 100), 2)
        c["buy_rate_users_without_device_%"] = round(float(u2.loc[~has_dev, "first_real"].notna().mean() * 100), 2)
        pl = u2.groupby(u2["platform"].fillna("нет устройства")).agg(
            users=("created_at", "size"), trial=("first_trial", lambda s: s.notna().sum()),
            bought=("first_real", lambda s: s.notna().sum()))
        pl["trial_rate_%"] = (pl["trial"] / pl["users"] * 100).round(2)
        pl["buy_rate_%"] = (pl["bought"] / pl["users"] * 100).round(2)
        save(pl.sort_values("users", ascending=False).reset_index(), "conversion_by_platform.csv")
    # графики
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    dist.plot.bar(ax=ax[0], color="#5749FF")
    ax[0].set_title("Сколько дней от регистрации до первой покупки")
    ax[0].set_ylabel("покупателей")
    steps = [("Регистрации", len(u)), ("Оплатили триал", int(u["first_trial"].notna().sum())),
             ("Купили тариф", len(buyers)), ("Купили повторно", int((buyers["n_real"] >= 2).sum()))]
    ax[1].barh([s[0] for s in steps][::-1], [s[1] for s in steps][::-1], color="#00D1EE")
    ax[1].set_title("Воронка")
    fig_save("conversion.png")


# --------------------------------------------------------------------------- гипотеза 1: мультиаккаунты
def h_multiaccount(users, devices, ext, sessions_ip, ref_used, u):
    log("Гипотеза: мультиаккаунты ради триала")
    c = CHECKS.setdefault("multiaccount", {})
    us = users[["id", "created_at", "trial_used_at", "appmetrica_device_id", "ga4_client_id", "email"]].copy()
    us["created_at"] = to_dt(us["created_at"])
    us["trial_used_at"] = to_dt(us["trial_used_at"])
    us["norm_email"] = us["email"].map(norm_email)
    keysets = {}
    if devices is not None:
        keysets["device"] = devices[["user_id", "device_identifier"]].dropna().rename(columns={"device_identifier": "key"})
    keysets["appmetrica"] = us[["id", "appmetrica_device_id"]].dropna().rename(
        columns={"id": "user_id", "appmetrica_device_id": "key"})
    if ext is not None:
        e = ext.dropna(subset=["user_id", "account_id"]).copy()
        e["key"] = e["service_name"].fillna("") + ":" + e["account_id"]
        keysets["external_account"] = e[["user_id", "key"]]
    weak = {
        "ga4": us[["id", "ga4_client_id"]].dropna().rename(columns={"id": "user_id", "ga4_client_id": "key"}),
        "email_alias": us[["id", "norm_email"]].dropna().rename(columns={"id": "user_id", "norm_email": "key"}),
    }
    if sessions_ip is not None:
        weak["ip"] = sessions_ip.rename(columns={"ip_address": "key"})

    def clusters(sets):
        uf = UF()
        used = defaultdict(int)
        skipped = defaultdict(int)
        for kind, df in sets.items():
            df = df.drop_duplicates()
            grp = df.groupby("key")["user_id"].agg(list)
            for lst in grp:
                if len(lst) < 2:
                    continue
                if len(lst) > LIMITS.get(kind, MAX_GROUP):
                    skipped[kind] += 1
                    continue
                used[kind] += 1
                for x in lst[1:]:
                    uf.union(lst[0], x)
        lab = pd.Series({x: uf.find(x) for x in list(uf.p)}, name="cluster")
        return lab, dict(used), dict(skipped)

    lab_strong, used_s, skip_s = clusters(keysets)
    c["strong_keys_groups_used"] = used_s
    c["strong_keys_groups_skipped_too_common"] = skip_s
    lab_all, used_a, skip_a = clusters({**keysets, **weak})
    c["all_keys_groups_used"] = used_a
    c["all_keys_groups_skipped_too_common"] = skip_a

    def describe(lab, tag):
        t = us.set_index("id")
        d = t.join(lab, how="inner")
        g = d.groupby("cluster")
        cl = g.agg(size=("created_at", "size"), n_trial=("trial_used_at", lambda s: s.notna().sum()),
                   first_reg=("created_at", "min"), last_reg=("created_at", "max"))
        cl["span_days"] = ((cl["last_reg"] - cl["first_reg"]).dt.total_seconds() / 86400).round(2)
        n_tr_total = int(us["trial_used_at"].notna().sum())
        multi = cl[cl["n_trial"] >= 2]
        c[f"{tag}_clusters"] = int(len(cl))
        c[f"{tag}_accounts_in_clusters"] = int(cl["size"].sum())
        c[f"{tag}_cluster_size"] = q(cl["size"], (0.5, 0.9, 0.99, 1.0))
        c[f"{tag}_largest_cluster"] = int(cl["size"].max())
        m10 = cl[(cl["n_trial"] >= 2) & (cl["size"] <= 10)]
        c[f"{tag}_size_le10_clusters_with_2plus_trials"] = int(len(m10))
        c[f"{tag}_size_le10_extra_trials"] = int((m10["n_trial"] - 1).sum())
        c[f"{tag}_size_le10_extra_trials_share_%"] = round(float((m10["n_trial"] - 1).sum() / max(n_tr_total, 1) * 100), 2)
        c[f"{tag}_clusters_with_2plus_trials"] = int(len(multi))
        c[f"{tag}_extra_trials"] = int((multi["n_trial"] - 1).sum())
        c[f"{tag}_extra_trials_share_of_all_trials_%"] = round(float((multi["n_trial"] - 1).sum() / max(n_tr_total, 1) * 100), 2)
        save(cl.sort_values(["n_trial", "size"], ascending=False).head(500).reset_index(), f"multiaccount_clusters_{tag}.csv")
        fig, ax = plt.subplots(figsize=(6, 4))
        cl["size"].clip(upper=15).value_counts().sort_index().plot.bar(ax=ax, color="#FF69B1")
        ax.set_title(f"Размер групп связанных аккаунтов ({tag})")
        ax.set_xlabel("аккаунтов в группе (15 = 15 и больше)")
        fig_save(f"multiaccount_size_{tag}.png")
        # временной паттерн: новый аккаунт появляется после окончания триала прошлого
        gaps = []
        for cid, rows in d[d["trial_used_at"].notna()].groupby("cluster"):
            rows = rows.sort_values("created_at")
            if len(rows) < 2:
                continue
            reg = rows["created_at"].values
            tru = rows["trial_used_at"].values
            for i in range(1, len(rows)):
                gaps.append((reg[i] - tru[i - 1]) / np.timedelta64(1, "h"))
        gaps = pd.Series(gaps, dtype=float)
        if len(gaps):
            c[f"{tag}_hours_from_prev_trial_to_next_registration"] = q(gaps)
            c[f"{tag}_share_new_account_after_trial_end_72h_%"] = round(float((gaps >= 72).mean() * 100), 2)

    describe(lab_strong, "strong")
    describe(lab_all, "all")
    # дубли по алиасам почты и пустым почтам отдельно
    ne = us["norm_email"].dropna()
    c["email_alias_groups_2plus"] = int((ne.value_counts() >= 2).sum())

    # рефералы
    if ref_used is not None:
        r = ref_used.copy()
        r["created_at"] = to_dt(r["created_at"])
        cl = lab_strong.to_dict()
        r["same_cluster"] = [
            (cl.get(a) is not None and cl.get(a) == cl.get(b)) for a, b in zip(r["referal_user_id"], r["referer_user_id"])]
        tr_u = us.set_index("id")["trial_used_at"].notna()
        r["ref_trial"] = r["referal_user_id"].map(tr_u).fillna(False)
        r["ref_bought"] = r["referal_user_id"].map(u["first_real"].notna()).fillna(False) if u is not None else False

        def burst(s):
            t = s.sort_values().values
            if len(t) < 2:
                return len(t)
            j, best = 0, 1
            for i in range(len(t)):
                while (t[i] - t[j]) > np.timedelta64(60, "m"):
                    j += 1
                best = max(best, i - j + 1)
            return best

        g = r.groupby("referer_user_id")
        t = g.agg(referrals=("id", "size"), same_cluster=("same_cluster", "mean"), trials=("ref_trial", "mean"),
                  bought=("ref_bought", "mean"), first=("created_at", "min"), last=("created_at", "max"))
        t["max_in_60min"] = g["created_at"].apply(burst)
        t["suspicious"] = (t["referrals"] >= 5) & ((t["same_cluster"] >= 0.3) | (t["max_in_60min"] >= 3))
        c["referrals_total"] = int(len(r))
        c["referrers_total"] = int(len(t))
        c["referrers_with_5plus"] = int((t["referrals"] >= 5).sum())
        c["referrals_same_cluster_as_referrer_%"] = round(float(r["same_cluster"].mean() * 100), 2)
        c["suspicious_referrers"] = int(t["suspicious"].sum())
        c["referrals_from_suspicious_referrers"] = int(t.loc[t["suspicious"], "referrals"].sum())
        c["bought_rate_referred_%"] = round(float(r["ref_bought"].mean() * 100), 2)
        save(t.sort_values("referrals", ascending=False).head(100).reset_index(), "referral_farming_top.csv")
    return lab_all


# --------------------------------------------------------------------------- гипотеза 3: лимиты и реклама
def h_ads(adv, u):
    log("Гипотеза: лимиты бесплатного тарифа и просмотры рекламы")
    c = CHECKS.setdefault("ads_limits", {})
    a = adv.copy()
    a["created_at"] = to_dt(a["created_at"])
    a = a.dropna(subset=["created_at"])
    a["day"] = a["created_at"].dt.date
    a["month"] = a["created_at"].dt.to_period("M")
    per_day = a.groupby(["user_id", "day"]).size()
    per_month = a.groupby(["user_id", "month"]).size()
    c["ad_views_total"] = int(len(a))
    c["users_with_ad_views"] = int(a["user_id"].nunique())
    c["ad_views_per_user_day"] = q(per_day, (0.5, 0.75, 0.9, 0.99))
    c["ad_views_per_user_month"] = q(per_month, (0.5, 0.75, 0.9, 0.99))
    c["share_user_days_with_2plus_views_%"] = round(float((per_day >= 2).mean() * 100), 2)
    c["share_user_months_with_5plus_views_%"] = round(float((per_month >= 5).mean() * 100), 2)
    bym = a.groupby("month").agg(views=("id", "size"), users=("user_id", "nunique"))
    save(bym.reset_index().astype({"month": str}), "ads_by_month.csv")
    if u is not None:
        viewers = set(a["user_id"])
        flag = u.index.isin(viewers)
        c["buy_rate_ad_viewers_%"] = round(float(u.loc[flag, "first_real"].notna().mean() * 100), 2) if flag.any() else None
        c["buy_rate_non_viewers_%"] = round(float(u.loc[~flag, "first_real"].notna().mean() * 100), 2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    per_day.clip(upper=10).value_counts().sort_index().plot.bar(ax=ax[0], color="#6C69FF")
    ax[0].set_title("Просмотров рекламы за день (10 = 10+)")
    bym["views"].plot(ax=ax[1], marker="o", color="#00E1B4")
    ax[1].set_title("Просмотры рекламы по месяцам")
    fig_save("ads.png")
    c["note"] = ("В БД нет объёма трафика (user_connection_logs хранит только факт подключения). "
                 "Оптимальные лимиты в МБ считаются по логам трафика из logs.zip; здесь реклама служит "
                 "прокси: сколько пользователей упирается в лимит.")


# --------------------------------------------------------------------------- гипотеза 4: баны и ошибки
def h_incidents(blocks, tasks, users, u):
    log("Гипотеза: паттерны ошибок (баны по лимиту запросов, ошибки создания нод)")
    c = CHECKS.setdefault("incidents", {})
    if blocks is not None:
        b = blocks.copy()
        b["start"] = to_dt(b["block_start"])
        b["end"] = to_dt(b["block_end"])
        b["dur_min"] = (b["end"] - b["start"]).dt.total_seconds() / 60
        b["month"] = b["start"].dt.to_period("M").astype(str)
        c["blocks_total"] = int(len(b))
        c["blocks_users"] = int(b["user_id"].nunique())
        c["blocks_by_type"] = b["type"].value_counts().to_dict()
        c["blocks_by_reason"] = b["block_reason"].value_counts().to_dict()
        c["negative_duration_blocks"] = int((b["dur_min"] < 0).sum())
        c["duration_min_quantiles"] = q(b["dur_min"], (0.01, 0.5, 0.99))
        neg = b[b["dur_min"] < 0]
        if len(neg):
            c["negative_duration_first_start"] = str(neg["start"].min())
            c["negative_duration_median_min"] = round(float(neg["dur_min"].median()), 1)
        per_user = b.groupby("user_id").size()
        c["users_with_3plus_blocks"] = int((per_user >= 3).sum())
        b = b.sort_values(["user_id", "start"])
        b["gap_min"] = b.groupby("user_id")["start"].diff().dt.total_seconds() / 60
        c["reblock_gap_min"] = q(b["gap_min"], (0.25, 0.5, 0.75, 0.9))
        c["reblock_within_60min_share_of_repeats_%"] = round(float((b["gap_min"].dropna() <= 60).mean() * 100), 2)
        # сравнение периодов: бан с отрицательной длительностью (сразу «истёк») vs нормальный
        b["neg"] = b["dur_min"] < 0
        pr = b.groupby("neg")["gap_min"].apply(lambda s: round(float((s.dropna() <= 60).mean() * 100), 2))
        c["reblock_within_60min_%_by_negative_duration"] = {str(k): v for k, v in pr.items()}
        if users is not None:
            reg = to_dt(users.set_index("id")["created_at"])
            first = b.groupby("user_id")["start"].min()
            d = (first - reg.reindex(first.index)).dt.total_seconds() / 86400
            c["days_registration_to_first_block"] = q(d)
        if u is not None:
            ids = set(b["user_id"])
            fl = u.index.isin(ids)
            c["buy_rate_blocked_users_%"] = round(float(u.loc[fl, "first_real"].notna().mean() * 100), 2) if fl.any() else None
            c["buy_rate_other_users_%"] = round(float(u.loc[~fl, "first_real"].notna().mean() * 100), 2)
        bm = b.groupby(["month", "neg"]).size().unstack(fill_value=0)
        save(bm.reset_index(), "blocks_by_month.csv")
        fig, ax = plt.subplots(figsize=(8, 4))
        bm.plot.bar(stacked=True, ax=ax, color=["#6C69FF", "#FF69B1"][: bm.shape[1]])
        ax.set_title("Блокировки по месяцам (розовое — конец раньше начала)")
        fig_save("blocks.png")
    if tasks is not None:
        t = tasks.copy()
        t["created_at"] = to_dt(t["created_at"])
        t["op"] = np.where(t["name"].fillna("").str.startswith("Создание"), "create",
                           np.where(t["name"].fillna("").str.startswith("Обновление"), "update", "other"))
        t["ip"] = t["name"].fillna("").str.extract(r"(\d+\.\d+\.\d+\.\d+)")
        t["failed"] = t["error_msg"].notna()

        def cls(e):
            if not isinstance(e, str):
                return None
            e = e.lower()
            if "unable to authenticate" in e:
                return "ssh: не подошёл пароль/метод"
            if "timed out" in e or "refused" in e:
                return "ssh: таймаут/отказ порта"
            if "reset by peer" in e or "connection lost" in e:
                return "ssh: обрыв соединения"
            if "remark" in e:
                return "remna: remark длиннее 40 символов"
            if "decode response" in e or "unknown response" in e:
                return "remna: некорректный ответ API"
            if "sftp" in e:
                return "ssh: нет SFTP"
            return "прочее"

        t["err_class"] = t["error_msg"].map(cls)
        c["tasks_total"] = int(len(t))
        c["tasks_failed"] = int(t["failed"].sum())
        c["failed_share_create_%"] = round(float(t.loc[t["op"] == "create", "failed"].mean() * 100), 2)
        c["failed_share_update_%"] = round(float(t.loc[t["op"] == "update", "failed"].mean() * 100), 2)
        ec = t["err_class"].value_counts()
        save(ec.rename_axis("error").reset_index(name="count"), "task_errors.csv")
        c["error_classes"] = ec.to_dict()
        # после ошибки по тому же IP потом была успешная попытка?
        t = t.sort_values("created_at")
        fixed, total = 0, 0
        for ip, g in t[t["ip"].notna()].groupby("ip"):
            f = g["failed"].values
            if f.any():
                total += 1
                first_fail = int(np.argmax(f))
                if (~f[first_fail:]).any():
                    fixed += 1
        c["ips_with_error"] = total
        c["ips_with_error_later_succeeded_%"] = round(fixed / total * 100, 2) if total else None
        fig, ax = plt.subplots(figsize=(8, 4))
        ec.sort_values().plot.barh(ax=ax, color="#C376FF")
        ax.set_title("Ошибки задач создания/обновления нод")
        fig_save("task_errors.png")


# --------------------------------------------------------------------------- логи подключений (чанками)
def h_connections():
    files = sorted(glob.glob(os.path.join(DATA, "user_connection_logs*.csv")))
    if not files:
        log("  [пропуск] нет user_connection_logs*.csv")
        return None
    log("Логи подключений (чанками):", len(files), "файлов")
    parts = []
    for f in files:
        for ch in pd.read_csv(f, sep=";", header=None, names=SCHEMA["user_connection_logs"], usecols=["user_id", "created_at"],
                              dtype=str, chunksize=2_000_000, on_bad_lines="skip", na_values=NA, keep_default_na=False):
            ch["day"] = ch["created_at"].str.slice(0, 10)
            parts.append(ch.groupby(["user_id", "day"]).size().rename("n").reset_index())
        log("  ", os.path.basename(f))
        if len(parts) > 40:
            parts = [pd.concat(parts).groupby(["user_id", "day"], as_index=False)["n"].sum()]
    d = pd.concat(parts).groupby(["user_id", "day"], as_index=False)["n"].sum()
    d["day"] = pd.to_datetime(d["day"], errors="coerce")
    act = d.groupby("user_id").agg(first_conn=("day", "min"), last_conn=("day", "max"),
                                   active_days=("day", "nunique"), connections=("n", "sum"))
    return act


def h_activity(act, u):
    c = CHECKS.setdefault("activity", {})
    j = u.join(act, how="left")
    c["users_with_connections"] = int(j["first_conn"].notna().sum())
    c["active_days_buyers"] = q(j.loc[j["first_real"].notna(), "active_days"], (0.25, 0.5, 0.75))
    c["active_days_non_buyers"] = q(j.loc[j["first_real"].isna(), "active_days"], (0.25, 0.5, 0.75))
    d = (j["first_real"] - j["first_conn"]).dt.total_seconds() / 86400
    c["days_first_connection_to_purchase"] = q(d[d >= 0])
    save(act.describe().reset_index(), "activity_describe.csv")



# --------------------------------------------------------------------------- клиентские логи инцидентов (logs.zip)
LOG_LINE = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s+(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)\s+\[([A-Z])\]\s?(.*)$")
_NORM = [
    (re.compile(r"eyJ[\w\-]+\.[\w\-]+\.[\w\-]*"), "<jwt>"),
    (re.compile(r"Bearer\s+\S+"), "Bearer <t>"),
    (re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+"), "<email>"),
    (re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b"), "<uuid>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"\b[0-9a-fA-F]{12,}\b"), "<hex>"),
    (re.compile(r"/Users/[^\s]+|[A-Za-z]:\\[^\s]+"), "<path>"),
    (re.compile(r"(?<!\d)(?![45]\d\d(?!\d))\d+"), "N"),  # коды 4xx/5xx оставляем
]
ERR_CLASSES = [  # (класс, регулярка по нормализованному тексту ошибки)
    ("401: токен недействителен", re.compile(r"\b401\b|N unauthor|unauthori[sz]ed|token expired", re.I)),
    ("таймаут", re.compile(r"timed? ?out|timeout|deadline", re.I)),
    ("нет сети/DNS", re.compile(r"socketexception|failed host lookup|no address|network is unreachable|dns|no internet|connection (refused|reset|closed)", re.I)),
    ("websocket", re.compile(r"websocket", re.I)),
    ("VPN/Xray/ядро", re.compile(r"xray|vpn|tunnel|v2ray|singbox|sing-box|core", re.I)),
    ("оплата/покупка", re.compile(r"purchase|payment|billing|store|receipt|yookassa", re.I)),
    ("сервер 5xx", re.compile(r"\b5\d\d\b|N internal server|bad gateway|service unavailable", re.I)),
    ("лимит/блокировка", re.compile(r"\b429\b|too many|rate limit|banned|blocked|limit", re.I)),
    ("push/FCM", re.compile(r"fcm|firebase|push|hms", re.I)),
]


def _norm(t):
    for rx, rep in _NORM:
        t = rx.sub(rep, t)
    return t[:140].strip()


def _err_class(t):
    for name, rx in ERR_CLASSES:
        if rx.search(t):
            return name
    return "прочее"


def _iter_log_files(path):
    """Отдаёт (user_id, имя_файла, текст) для logs.zip с вложенными архивами или для распакованной папки."""
    import io
    import zipfile

    def from_zip(zf, user, depth=0):
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            low = name.lower()
            parts = [x for x in name.replace("\\", "/").split("/") if x]
            u = user
            if u is None:
                for i, x in enumerate(parts[:-1]):
                    if x.isdigit():
                        u = x
                        break
            if low.endswith(".zip") and depth < 3:
                try:
                    with zf.open(info) as fh:
                        inner = zipfile.ZipFile(io.BytesIO(fh.read()))
                    yield from from_zip(inner, u, depth + 1)
                except Exception as e:  # noqa: BLE001
                    log("  не открыт архив", name, e)
            elif low.endswith((".log", ".txt")):
                with zf.open(info) as fh:
                    raw = fh.read()
                yield u, name, raw.decode("utf-8", errors="replace")

    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for fn in files:
                fp = os.path.join(root, fn)
                rel = os.path.relpath(fp, path).replace("\\", "/").split("/")
                user = next((x for x in rel[:-1] if x.isdigit()), None)
                if fn.lower().endswith(".zip"):
                    with zipfile.ZipFile(fp) as zf:
                        yield from from_zip(zf, user, 1)
                elif fn.lower().endswith((".log", ".txt")):
                    with open(fp, "rb") as fh:
                        yield user, fn, fh.read().decode("utf-8", errors="replace")
    else:
        with zipfile.ZipFile(path) as zf:
            yield from from_zip(zf, None)


def h_client_logs(path, u=None):
    """Клиентские логи приложений: классы ошибок, что происходит перед ошибкой, связь с ОС, версией и покупкой."""
    log("Гипотеза: поведение перед типовыми ошибками (клиентские логи)")
    c = CHECKS.setdefault("client_logs", {})
    files = errs = 0
    err_cls, err_tpl = defaultdict(int), defaultdict(int)
    prec1, prec2 = defaultdict(int), defaultdict(int)
    by_os, by_ver = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])   # [файлов, файлов с ошибкой]
    cls_by_os = defaultdict(int)
    user_files, user_errs = defaultdict(int), defaultdict(int)
    first_err_s, per_file_errs, file_span_min = [], [], []
    for user, name, text in _iter_log_files(path):
        files += 1
        events = []  # (ts, level, key, short)
        osn = ver = None
        cur = None
        for line in text.splitlines():
            m = LOG_LINE.match(line)
            if m:
                tag, _thr, ts, lvl, msg = m.groups()
                if osn is None:
                    mo = re.search(r"Running on (Os\.\w+).*?App version ([\w.\-+]+)", msg)
                    if mo:
                        osn, ver = mo.group(1), mo.group(2)
                try:
                    t = pd.Timestamp(ts)
                except Exception:  # noqa: BLE001
                    t = None
                cur = [t, lvl, tag, _norm(msg)]
                events.append(cur)
            elif cur is not None and cur[1] == "E" and len(cur[3]) < 140:
                cur[3] = (cur[3] + " " + _norm(line))[:140]   # продолжение строки ошибки
        if not events:
            continue
        osn, ver = osn or "?", ver or "?"
        e_idx = [i for i, e in enumerate(events) if e[1] == "E"]
        by_os[osn][0] += 1
        by_ver[ver][0] += 1
        user_files[user] += 1
        per_file_errs.append(len(e_idx))
        t0 = events[0][0]
        if t0 is not None and events[-1][0] is not None:
            file_span_min.append((events[-1][0] - t0).total_seconds() / 60)
        if e_idx:
            by_os[osn][1] += 1
            by_ver[ver][1] += 1
            user_errs[user] += len(e_idx)
            if t0 is not None and events[e_idx[0]][0] is not None:
                first_err_s.append((events[e_idx[0]][0] - t0).total_seconds())
        for i in e_idx:
            errs += 1
            tag, tpl = events[i][2], events[i][3]
            cl = _err_class(tpl)
            err_cls[cl] += 1
            cls_by_os[(osn, cl)] += 1
            err_tpl[(tag, tpl)] += 1
            p1 = events[i - 1] if i >= 1 else None
            p2 = events[i - 2] if i >= 2 else None
            if p1 and p1[1] != "E":
                prec1[(cl, p1[2] + ": " + p1[3][:70])] += 1
            if p1 and p2 and p1[1] != "E":
                prec2[(cl, p2[2] + " -> " + p1[2])] += 1
    c["files"] = files
    c["users_with_logs"] = int(len([k for k in user_files if k is not None]))
    c["errors_total"] = errs
    c["files_with_error_%"] = round(100 * sum(1 for x in per_file_errs if x) / max(len(per_file_errs), 1), 2)
    c["errors_per_file"] = q(pd.Series(per_file_errs), (0.5, 0.75, 0.9, 0.99))
    if first_err_s:
        c["seconds_from_log_start_to_first_error"] = q(pd.Series(first_err_s))
    if file_span_min:
        c["log_span_minutes"] = q(pd.Series(file_span_min))
    c["error_classes"] = dict(sorted(err_cls.items(), key=lambda x: -x[1]))
    save(pd.DataFrame([(k, v) for k, v in sorted(err_cls.items(), key=lambda x: -x[1])], columns=["error_class", "count"]),
         "client_error_classes.csv")
    save(pd.DataFrame([(t, m, n) for (t, m), n in sorted(err_tpl.items(), key=lambda x: -x[1])[:100]],
                      columns=["tag", "message_template", "count"]), "client_error_templates.csv")
    save(pd.DataFrame([(cl, p, n) for (cl, p), n in sorted(prec1.items(), key=lambda x: -x[1])[:150]],
                      columns=["error_class", "event_right_before", "count"]), "client_error_precursors.csv")
    save(pd.DataFrame([(cl, p, n) for (cl, p), n in sorted(prec2.items(), key=lambda x: -x[1])[:100]],
                      columns=["error_class", "two_tags_before", "count"]), "client_error_precursor_tags.csv")
    rows = [(k, v[0], v[1], round(100 * v[1] / v[0], 2)) for k, v in by_os.items()]
    save(pd.DataFrame(rows, columns=["os", "files", "files_with_error", "share_%"]).sort_values("files", ascending=False),
         "client_errors_by_os.csv")
    rows = [(k, v[0], v[1], round(100 * v[1] / v[0], 2)) for k, v in by_ver.items() if v[0] >= 3]
    save(pd.DataFrame(rows, columns=["app_version", "files", "files_with_error", "share_%"]).sort_values("app_version"),
         "client_errors_by_version.csv")
    ue = pd.Series({k: v for k, v in user_errs.items() if k is not None}, dtype="float")
    uf = pd.Series({k: v for k, v in user_files.items() if k is not None}, dtype="float")
    if len(uf):
        c["users_with_errors_%"] = round(100 * len(ue) / len(uf), 2)
        c["errors_per_user_with_errors"] = q(ue, (0.5, 0.9, 0.99)) if len(ue) else {}
    if u is not None and len(uf):
        ids = pd.Index([int(k) for k in uf.index if str(k).isdigit()])
        bought = u["first_real"].notna()
        common = ids.intersection(u.index)
        if len(common):
            has_err = pd.Series({int(k): (k in ue.index) for k in uf.index if str(k).isdigit()}).reindex(common)
            b = bought.reindex(common)
            c["buy_rate_users_with_errors_%"] = round(float(b[has_err].mean() * 100), 2) if has_err.any() else None
            c["buy_rate_users_logs_without_errors_%"] = round(float(b[~has_err].mean() * 100), 2) if (~has_err).any() else None
            c["users_with_logs_found_in_db"] = int(len(common))
    if err_cls:
        s = pd.Series(err_cls).sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        s.plot.barh(ax=ax, color="#6c6cff")
        ax.set_title("Классы ошибок в клиентских логах")
        fig_save("client_error_classes.png")
    log(f"  файлов логов: {files}, ошибок: {errs}")


# --------------------------------------------------------------------------- main
def main():
    global OUT, DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir", nargs="?", default="out")
    ap.add_argument("--logs", action="store_true", help="разобрать user_connection_logs*.csv (медленно)")
    ap.add_argument("--client-logs", default=None, help="путь к logs.zip (или распакованной папке) с клиентскими логами")
    ap.add_argument("--only-client-logs", action="store_true", help="посчитать только клиентские логи (нужны users.csv и orders.csv для связи с покупкой)")
    ap.add_argument("--tz-shift", default="auto", help="сдвиг users.* к времени orders в часах или auto")
    ap.add_argument("--paid-statuses", default=None, help="статусы оплаченных заказов через запятую")
    a = ap.parse_args()
    DATA, OUT = a.data_dir, a.out_dir
    os.makedirs(OUT, exist_ok=True)
    paid = a.paid_statuses.split(",") if a.paid_statuses else None

    if a.only_client_logs and a.client_logs:
        uu = None
        us_, od_ = load("users", usecols=["id", "created_at", "trial_used_at"]), load("orders")
        if us_ is not None and od_ is not None:
            uu, _ = prepare_purchases(us_, od_, paid, a.tz_shift)
        h_client_logs(a.client_logs, uu)
        with open(os.path.join(OUT, "checks_client_logs.json"), "w", encoding="utf-8") as f:
            json.dump(CHECKS.get("client_logs", {}), f, ensure_ascii=False, indent=2, default=str)
        log("Готово. Результаты в", OUT)
        return

    log("Загрузка таблиц")
    users = load("users", usecols=["id", "email", "created_at", "trial_used_at", "referrer_user_id",
                                   "ga4_client_id", "appmetrica_device_id"])
    orders = load("orders")
    devices = load("devices", usecols=["user_id", "device_identifier", "client_type", "os", "brand"])
    ext = load("external_accounts", usecols=["account_id", "service_name", "user_id"])
    adv = load("adv_view_history")
    blocks = load("user_blocks")
    tasks = load("task_history")
    ref_used = load("referral_code_used")

    sessions_ip = None
    if os.path.exists(path_of("sessions")):
        s = load("sessions", usecols=["user_id", "ip_address"])
        sessions_ip = s.dropna().drop_duplicates()
        del s

    u = None
    if users is not None and orders is not None:
        u, _ = prepare_purchases(users, orders, paid, a.tz_shift)
        h_conversion(u, devices)
    if users is not None:
        h_multiaccount(users, devices, ext, sessions_ip, ref_used, u)
    if adv is not None:
        h_ads(adv, u)
    h_incidents(blocks, tasks, users, u)
    if a.logs and u is not None:
        act = h_connections()
        if act is not None:
            h_activity(act, u)

    if a.client_logs:
        h_client_logs(a.client_logs, u)

    with open(os.path.join(OUT, "checks.json"), "w", encoding="utf-8") as f:
        json.dump(CHECKS, f, ensure_ascii=False, indent=2, default=str)
    log("Готово. Результаты в", OUT)


if __name__ == "__main__":
    sys.exit(main())
