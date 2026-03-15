from __future__ import annotations

import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Literal

SCRIPT_DIR = Path(__file__).resolve().parent

# --------------------------------
# Inputs: MAU and PDF scenarios
# --------------------------------
maus = np.array([1, 5, 10, 100, 1_000, 10_000, 100_000], dtype=float)
pdfs = np.array([10, 100, 1_000], dtype=float)

# --------------------------------
# App assumptions (edit as needed)
# --------------------------------
assumptions = {
    # Request and traffic model
    "function_invocations_per_mau": 50,     # server-side requests per MAU per month
    "edge_requests_per_mau": 120,           # edge/CDN requests per MAU per month
    "transfer_gb_per_mau": 0.02,            # GB served per MAU per month (~20MB)
    "avg_db_payload_kb_per_request": 10.0,  # average DB-related payload size per request (KB)

    # PDF model
    "pdf_size_gb": 0.02,                    # 20MB per PDF
    "ingest_cpu_seconds_per_pdf": 300,      # 5 minutes active CPU
    "ingest_instance_lifetime_seconds_per_pdf": 600,  # 10 minutes billed memory time
    "ingest_memory_gb": 2.0,

    # Storage and DB footprint model (prototype defaults)
    "base_db_size_gb": 0.05,                # extracted tables are small (50MB)
    "base_storage_gb": 0.0,                 # set >0 if storing PDFs in Supabase Storage or elsewhere
    "store_pdfs_in_supabase_storage": True, # if False, PDFs are stored elsewhere, not counted against Supabase storage
}

HOURS_PER_MONTH = 730.0

# --------------------------------
# Labor assumptions (edit as needed)
# --------------------------------
labor = {
    # Student prototype phase
    "prototype_hourly_rate_usd": 0.0,        # $0 during student project phase

    # Production phase (once a given architecture leaves free-tier runway)
    "production_hourly_rate_usd": 24.24,     # Namibia estimate (you can set 60–120 for US-based comps)
    "production_monthly_hours": 160.0,       # total team hours/month once in production
}

# --------------------------------
# OPTIONAL LLM parsing assumptions + pricing (USD)
# --------------------------------
llm = {
    "enabled": True,  # does not change the first 2 graphs; only used for the 3rd "optional" graph

    # How often an LLM is called
    # 1) Per user natural-language query (e.g., "updated CAPEX for X")
    "llm_calls_per_mau": 0.10,  # 10% of MAU do an LLM-processed query per month

    # 2) Per PDF ingestion (LLM-assisted extraction). Set 0 if you do non-LLM parsing.
    "llm_calls_per_pdf": 2.0,   # e.g., 2 calls per PDF for summarizing + schema extraction

    # Typical token usage per call
    "input_tokens_per_call": 4000,
    "output_tokens_per_call": 800,

    # Model pricing per 1M tokens (defaults: GPT-4.1 mini)
    # GPT-4.1 mini: $0.40 input / 1M, $1.60 output / 1M.  (OpenAI official pages)
    "input_cost_per_1m": 0.40,
    "output_cost_per_1m": 1.60,

    # Optional: embeddings cost if you do semantic search / retrieval
    # text-embedding-3-small: $0.02 per 1M tokens (OpenAI official pages)
    "use_embeddings": False,
    "embedding_tokens_per_pdf": 50_000,      # tokens embedded per PDF (rough)
    "embedding_cost_per_1m": 0.02,
}

# --------------------------------
# Pricing inputs (USD)
# --------------------------------
vercel = {
    "pro_seat": 20.0,
    "included_credit": 20.0,
    "included_edge_requests": 10_000_000,
    "edge_overage_per_million_cpt": 2.80,
    "included_transfer_gb": 1024.0,
    "transfer_overage_per_gb_cpt": 0.28,
    "included_func_invocations": 1_000_000,
    "invocation_overage_per_million": 0.60,
    "cpu_per_hour_cpt": 0.200,
    "mem_per_gb_hr_cpt": 0.0166,
    "app_cpu_sec_per_invocation": 0.05,
    "app_instance_lifetime_sec": 0.2,
    "app_memory_gb": 0.5,

    # Hobby heuristic caps for runway
    "hobby_included_transfer_gb": 100.0,
    "hobby_included_func_invocations": 1_000_000,
    "hobby_included_edge_requests": 10_000_000,
}

supabase = {
    "pro_base": 25.0,
    "included_mau_pro": 100_000,
    "mau_overage": 0.00325,
    "included_egress_gb_pro": 250.0,
    "egress_overage_per_gb": 0.09,
    "included_db_gb_pro": 8.0,
    "db_overage_per_gb": 0.125,
    "included_storage_gb_pro": 100.0,
    "storage_overage_per_gb": 0.021,

    # Free tier caps
    "free_db_gb": 0.5,
    "free_storage_gb": 1.0,
    "free_egress_gb": 5.0,
    "free_mau": 50_000,
}

render = {
    "included_bandwidth_gb_hobby": 100.0,
    "bandwidth_overage_per_gb": 0.15,
    "standard_instance": 25.0,
    "postgres_basic_1gb": 19.0,
    "service_disk_per_gb": 0.25,
    "avg_log_disk_gb": 5.0,

    "free_instance_hours_per_month": 750.0,
    "free_postgres_expires_days": 30,
}

gcp = {
    "run_cpu_per_vcpu_sec": 0.000024,
    "run_mem_per_gib_sec": 0.0000025,
    "run_requests_per_million": 0.40,
    "run_free_vcpu_sec": 180_000.0,
    "run_free_gib_sec": 360_000.0,
    "run_free_requests": 2_000_000.0,
    "jobs_cpu_per_vcpu_sec": 0.000018,
    "jobs_mem_per_gib_sec": 0.000002,
    "jobs_free_vcpu_sec": 240_000.0,
    "jobs_free_gib_sec": 450_000.0,
    "cloudsql_vcpu_per_hour_start": 0.0413,
    "cloudsql_mem_gb_per_hour_start": 0.0070,
    "storage_standard_per_gib_hour": 0.000027397,
    "cdn_cache_egress_per_gib_first10tib": 0.09,
}

# --------------------------------
# Helper functions
# --------------------------------
def pdf_storage_gb(pdf_count: float) -> float:
    return pdf_count * assumptions["pdf_size_gb"]

def supabase_db_egress_gb(mau: float) -> float:
    server_reqs = mau * assumptions["function_invocations_per_mau"]
    return server_reqs * assumptions["avg_db_payload_kb_per_request"] / (1024 * 1024)

def supabase_storage_gb_for_scenario(pdf_count: float) -> float:
    base = assumptions["base_storage_gb"]
    if assumptions["store_pdfs_in_supabase_storage"]:
        base += pdf_storage_gb(pdf_count)
    return base

def labor_cost_monthly(is_free: bool) -> float:
    if is_free:
        return 0.0
    return labor["production_hourly_rate_usd"] * labor["production_monthly_hours"]

# --------------------------------
# Paid infra cost models
# --------------------------------
def vercel_cost_pro(
    mau: float,
    pdf: float,
    seats: int = 4,
    include_ingest_on_vercel: bool = False,
) -> float:
    base = seats * vercel["pro_seat"]

    total_func_inv = mau * assumptions["function_invocations_per_mau"]
    total_cpu_sec = total_func_inv * vercel["app_cpu_sec_per_invocation"]
    total_mem_gb_sec = total_func_inv * vercel["app_memory_gb"] * vercel["app_instance_lifetime_sec"]

    if include_ingest_on_vercel:
        total_func_inv += pdf
        total_cpu_sec += pdf * assumptions["ingest_cpu_seconds_per_pdf"]
        total_mem_gb_sec += pdf * assumptions["ingest_memory_gb"] * assumptions["ingest_instance_lifetime_seconds_per_pdf"]

    inv_over = max(0.0, total_func_inv - vercel["included_func_invocations"])
    inv_cost = (inv_over / 1_000_000.0) * vercel["invocation_overage_per_million"]

    cpu_cost = (total_cpu_sec / 3600.0) * vercel["cpu_per_hour_cpt"]
    mem_cost = (total_mem_gb_sec / 3600.0) * vercel["mem_per_gb_hr_cpt"]

    edge_requests = mau * assumptions["edge_requests_per_mau"]
    edge_over = max(0.0, edge_requests - vercel["included_edge_requests"])
    edge_cost = (edge_over / 1_000_000.0) * vercel["edge_overage_per_million_cpt"]

    transfer_gb = mau * assumptions["transfer_gb_per_mau"]
    transfer_over = max(0.0, transfer_gb - vercel["included_transfer_gb"])
    transfer_cost = transfer_over * vercel["transfer_overage_per_gb_cpt"]

    usage = inv_cost + cpu_cost + mem_cost + edge_cost + transfer_cost
    usage_net = max(0.0, usage - vercel["included_credit"])
    return base + usage_net

def supabase_cost_pro(mau: float, db_egress_gb_val: float, pdf_count: float) -> float:
    base = supabase["pro_base"]

    mau_over = max(0.0, mau - supabase["included_mau_pro"])
    mau_cost = mau_over * supabase["mau_overage"]

    egress_over = max(0.0, db_egress_gb_val - supabase["included_egress_gb_pro"])
    egress_cost = egress_over * supabase["egress_overage_per_gb"]

    db_size_gb = assumptions["base_db_size_gb"]
    db_over = max(0.0, db_size_gb - supabase["included_db_gb_pro"])
    db_cost = db_over * supabase["db_overage_per_gb"]

    storage_gb = supabase_storage_gb_for_scenario(pdf_count)
    storage_over = max(0.0, storage_gb - supabase["included_storage_gb_pro"])
    storage_cost = storage_over * supabase["storage_overage_per_gb"]

    return base + mau_cost + egress_cost + db_cost + storage_cost

def render_stack_cost_paid(mau: float) -> float:
    scale = max(1, int(math.ceil(mau / 50_000.0)))
    web_cost = scale * render["standard_instance"]
    api_cost = scale * render["standard_instance"]
    worker_cost = render["standard_instance"]
    db_cost = render["postgres_basic_1gb"]
    disk_cost = (2 * scale + 1) * render["avg_log_disk_gb"] * render["service_disk_per_gb"]

    transfer_gb = mau * assumptions["transfer_gb_per_mau"]
    bw_over = max(0.0, transfer_gb - render["included_bandwidth_gb_hobby"])
    bw_cost = bw_over * render["bandwidth_overage_per_gb"]
    return web_cost + api_cost + worker_cost + db_cost + disk_cost + bw_cost

# NOTE: This is likely very inaccuate as pricing from google cloud is typically given through quotes for large corporations
# But, a free calculator does exist to put the pricing in the ballrange
def gcp_cloud_run_stack_cost(mau: float, pdf: float, mem_gib: float = 0.5) -> float:
    requests = mau * assumptions["function_invocations_per_mau"]
    vcpu_sec = requests * vercel["app_cpu_sec_per_invocation"]
    gib_sec = requests * vercel["app_instance_lifetime_sec"] * mem_gib

    req_over = max(0.0, requests - gcp["run_free_requests"])
    req_cost = (req_over / 1_000_000.0) * gcp["run_requests_per_million"]

    vcpu_over = max(0.0, vcpu_sec - gcp["run_free_vcpu_sec"])
    mem_over = max(0.0, gib_sec - gcp["run_free_gib_sec"])
    run_cost = vcpu_over * gcp["run_cpu_per_vcpu_sec"] + mem_over * gcp["run_mem_per_gib_sec"]

    job_vcpu_sec = pdf * assumptions["ingest_instance_lifetime_seconds_per_pdf"]
    job_gib_sec = pdf * assumptions["ingest_instance_lifetime_seconds_per_pdf"] * assumptions["ingest_memory_gb"]
    job_vcpu_over = max(0.0, job_vcpu_sec - gcp["jobs_free_vcpu_sec"])
    job_mem_over = max(0.0, job_gib_sec - gcp["jobs_free_gib_sec"])
    job_cost = job_vcpu_over * gcp["jobs_cpu_per_vcpu_sec"] + job_mem_over * gcp["jobs_mem_per_gib_sec"]

    cloudsql_compute = (2 * gcp["cloudsql_vcpu_per_hour_start"] + 8 * gcp["cloudsql_mem_gb_per_hour_start"]) * HOURS_PER_MONTH

    storage_gib = pdf * assumptions["pdf_size_gb"] * 1024 / 1000
    storage_cost = storage_gib * HOURS_PER_MONTH * gcp["storage_standard_per_gib_hour"]

    cdn_gib = mau * assumptions["transfer_gb_per_mau"] * 1024 / 1000
    cdn_egress_cost = cdn_gib * gcp["cdn_cache_egress_per_gib_first10tib"]

    return req_cost + run_cost + job_cost + cloudsql_compute + storage_cost + cdn_egress_cost

# --------------------------------
# Free-tier constraints (A and B only)
# --------------------------------
def free_tier_status(
    mau: float,
    pdf_count: float,
    render_worker_hours_per_month: float = 0.0,
) -> tuple[list[str], bool]:
    flags = []

    # Supabase free limits
    db_gb = assumptions["base_db_size_gb"]
    if db_gb > supabase["free_db_gb"]:
        flags.append("Supabase Free DB limit exceeded (500MB).")

    storage_gb = supabase_storage_gb_for_scenario(pdf_count)
    if storage_gb > supabase["free_storage_gb"]:
        flags.append("Supabase Free Storage limit exceeded (1GB).")

    egress_gb_val = supabase_db_egress_gb(mau)
    if egress_gb_val > supabase["free_egress_gb"]:
        flags.append("Supabase Free Egress limit exceeded (5GB/month).")

    if mau > supabase["free_mau"]:
        flags.append("Supabase Free MAU limit exceeded (50k MAU).")

    # Vercel hobby heuristic caps
    vercel_transfer = mau * assumptions["transfer_gb_per_mau"]
    if vercel_transfer > vercel["hobby_included_transfer_gb"]:
        flags.append("Vercel Hobby transfer cap exceeded (heuristic).")

    inv = mau * assumptions["function_invocations_per_mau"]
    if inv > vercel["hobby_included_func_invocations"]:
        flags.append("Vercel Hobby invocation cap exceeded (heuristic).")

    edge = mau * assumptions["edge_requests_per_mau"]
    if edge > vercel["hobby_included_edge_requests"]:
        flags.append("Vercel Hobby edge request cap exceeded (heuristic).")

    # Render free worker hours cap (only relevant for A)
    if render_worker_hours_per_month > render["free_instance_hours_per_month"]:
        flags.append("Render Free instance-hours exceeded (750 hours/month).")

    return flags, (len(flags) == 0)

def can_free_A(
    mau: float,
    pdf_count: float,
    render_worker_hours_per_month: float = 30.0,
) -> tuple[bool, list[str]]:
    flags, ok = free_tier_status(mau, pdf_count, render_worker_hours_per_month=render_worker_hours_per_month)
    return ok, flags

def can_free_B(mau: float, pdf_count: float) -> tuple[bool, list[str]]:
    flags, ok = free_tier_status(mau, pdf_count, render_worker_hours_per_month=0.0)
    return ok, flags

# --------------------------------
# Infra-only and Infra+Labor totals
# --------------------------------
def infra_costs_per_arch(
    mau: float,
    pdf_count: float,
    seats: int = 4,
) -> dict[str, float | bool]:
    db_egress = supabase_db_egress_gb(mau)
    sup_paid = supabase_cost_pro(mau, db_egress, pdf_count)

    A_paid = vercel_cost_pro(mau, pdf_count, seats=seats, include_ingest_on_vercel=False) + render["standard_instance"] + sup_paid
    B_paid = vercel_cost_pro(mau, pdf_count, seats=seats, include_ingest_on_vercel=True) + sup_paid
    C_paid = render_stack_cost_paid(mau)
    D_paid = gcp_cloud_run_stack_cost(mau, pdf_count)

    A_free_ok, _ = can_free_A(mau, pdf_count, render_worker_hours_per_month=30.0)
    B_free_ok, _ = can_free_B(mau, pdf_count)

    return {
        "A": 0.0 if A_free_ok else A_paid,
        "B": 0.0 if B_free_ok else B_paid,
        "C": C_paid,
        "D": D_paid,
        "A_free": A_free_ok,
        "B_free": B_free_ok
    }

def total_costs_per_arch(
    mau: float,
    pdf_count: float,
    seats: int = 4,
) -> dict[str, float]:
    infra = infra_costs_per_arch(mau, pdf_count, seats=seats)
    labor_A = labor_cost_monthly(is_free=infra["A_free"])
    labor_B = labor_cost_monthly(is_free=infra["B_free"])
    labor_CD = labor_cost_monthly(is_free=False)

    return {
        "A": infra["A"] + labor_A,
        "B": infra["B"] + labor_B,
        "C": infra["C"] + labor_CD,
        "D": infra["D"] + labor_CD,
    }

# --------------------------------
# OPTIONAL: LLM parsing cost model (add-on)
# --------------------------------
def llm_optional_monthly_cost(mau: float, pdf_count: float) -> float:
    """
    Returns optional LLM API monthly cost for:
      - MAU-driven natural language queries
      - PDF-driven extraction calls
      - (optional) embeddings per PDF
    """
    # Number of LLM calls
    calls_from_users = mau * llm["llm_calls_per_mau"]
    calls_from_pdfs = pdf_count * llm["llm_calls_per_pdf"]
    calls_total = calls_from_users + calls_from_pdfs

    in_tokens = calls_total * llm["input_tokens_per_call"]
    out_tokens = calls_total * llm["output_tokens_per_call"]

    cost = (in_tokens / 1_000_000.0) * llm["input_cost_per_1m"] + (out_tokens / 1_000_000.0) * llm["output_cost_per_1m"]

    if llm["use_embeddings"]:
        embed_tokens = pdf_count * llm["embedding_tokens_per_pdf"]
        cost += (embed_tokens / 1_000_000.0) * llm["embedding_cost_per_1m"]

    return cost

# --------------------------------
# Curves for plotting
# --------------------------------
def mau_range_1_to_100k(n: int = 90) -> np.ndarray:
    return np.unique(np.round(np.logspace(0, 5, n)).astype(int))

def cost_curve(
    pdf_fixed: float = 10,
    seats: int = 4,
    kind: Literal["infra", "total", "llm_addon", "total_plus_llm"] = "infra",
) -> pd.DataFrame:
    mau_range = mau_range_1_to_100k()
    rows = []
    for mau in mau_range:
        if kind == "infra":
            vals = infra_costs_per_arch(mau, pdf_fixed, seats=seats)
            rows.append({"MAU": mau, "A": vals["A"], "B": vals["B"], "C": vals["C"], "D": vals["D"]})
        elif kind == "total":
            vals = total_costs_per_arch(mau, pdf_fixed, seats=seats)
            rows.append({"MAU": mau, "A": vals["A"], "B": vals["B"], "C": vals["C"], "D": vals["D"]})
        elif kind == "llm_addon":
            # show just the addon itself
            addon = llm_optional_monthly_cost(mau, pdf_fixed)
            rows.append({"MAU": mau, "LLM_addon": addon})
        elif kind == "total_plus_llm":
            vals = total_costs_per_arch(mau, pdf_fixed, seats=seats)
            addon = llm_optional_monthly_cost(mau, pdf_fixed)
            rows.append({"MAU": mau, "A": vals["A"] + addon, "B": vals["B"] + addon, "C": vals["C"] + addon, "D": vals["D"] + addon, "LLM_addon": addon})
        else:
            raise ValueError("kind must be infra, total, llm_addon, or total_plus_llm")
    return pd.DataFrame(rows)

def plot_arch_lines(
    df_curve: pd.DataFrame,
    ylabel: str,
    title: str,
    savepath: Path | None = None,
) -> None:
    """Plot A/B/C/D columns; df_curve must have MAU and A, B, C, D."""
    plt.figure()
    plt.plot(df_curve["MAU"], df_curve["A"], marker="o", markersize=3, label="A")
    plt.plot(df_curve["MAU"], df_curve["B"], marker="o", markersize=3, label="B")
    plt.plot(df_curve["MAU"], df_curve["C"], marker="o", markersize=3, label="C")
    plt.plot(df_curve["MAU"], df_curve["D"], marker="o", markersize=3, label="D")
    plt.xscale("log")
    plt.ylim(bottom=0)
    plt.xlabel("MAU (log scale)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=150)
    plt.show()

def plot_single_series(
    df_curve: pd.DataFrame,
    value_col: str,
    ylabel: str,
    title: str,
    label: str | None = None,
    savepath: Path | None = None,
) -> None:
    """Plot one series (e.g. LLM_addon); df_curve must have MAU and value_col."""
    plt.figure()
    plt.plot(df_curve["MAU"], df_curve[value_col], marker="o", markersize=3, label=label or value_col)
    plt.xscale("log")
    plt.ylim(bottom=0)
    plt.xlabel("MAU (log scale)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=150)
    plt.show()

# --------------------------------
# Plot 3 graphs
# --------------------------------
baseline_pdfs = 10
seats = 4

# Graph 1: Infra-only
df_infra = cost_curve(pdf_fixed=baseline_pdfs, seats=seats, kind="infra")
plot_arch_lines(
    df_infra,
    ylabel="Infra cost (USD/mo)",
    title=f"Infra cost vs MAU | PDFs/mo={baseline_pdfs}",
    savepath=SCRIPT_DIR / "infra_cost_vs_mau.png",
)

# Graph 2: Infra + labor
df_total = cost_curve(pdf_fixed=baseline_pdfs, seats=seats, kind="total")
plot_arch_lines(
    df_total,
    ylabel="Total cost (USD/mo)",
    title=f"Total cost (infra + labor) vs MAU | PDFs/mo={baseline_pdfs}",
    savepath=SCRIPT_DIR / "total_cost_vs_mau.png",
)

# Graph 3: Total + LLM add-on
df_total_plus_llm = cost_curve(pdf_fixed=baseline_pdfs, seats=seats, kind="total_plus_llm")
plot_arch_lines(
    df_total_plus_llm,
    ylabel="Total + LLM (USD/mo)",
    title=f"Total + LLM add-on vs MAU | PDFs/mo={baseline_pdfs}",
    savepath=SCRIPT_DIR / "total_plus_llm_vs_mau.png",
)

# Graph 4: LLM add-on only
df_llm_only = cost_curve(pdf_fixed=baseline_pdfs, seats=seats, kind="llm_addon")
plot_single_series(
    df_llm_only,
    value_col="LLM_addon",
    ylabel="LLM add-on (USD/mo)",
    title=f"LLM add-on cost vs MAU | PDFs/mo={baseline_pdfs}",
    label="LLM add-on",
    savepath=SCRIPT_DIR / "llm_addon_vs_mau.png",
)

# --------------------------------
# Report tables (MAU × PDFs scenarios)
# --------------------------------
def scenario_table(
    maus: np.ndarray,
    pdfs: np.ndarray,
    seats: int = 4,
) -> pd.DataFrame:
    rows = []
    for mau in maus:
        for pdf in pdfs:
            totals = total_costs_per_arch(mau, pdf, seats=seats)
            rows.append({
                "MAU": int(mau),
                "PDFs/mo": int(pdf),
                "A": totals["A"],
                "B": totals["B"],
                "C": totals["C"],
                "D": totals["D"],
            })
    return pd.DataFrame(rows)

def scenario_table_infra(
    maus: np.ndarray,
    pdfs: np.ndarray,
    seats: int = 4,
) -> pd.DataFrame:
    rows = []
    for mau in maus:
        for pdf in pdfs:
            infra = infra_costs_per_arch(mau, pdf, seats=seats)
            rows.append({
                "MAU": int(mau),
                "PDFs/mo": int(pdf),
                "A": infra["A"],
                "B": infra["B"],
                "C": infra["C"],
                "D": infra["D"],
            })
    return pd.DataFrame(rows)

df_totals = scenario_table(maus, pdfs, seats=seats)
df_infra_only = scenario_table_infra(maus, pdfs, seats=seats)

print("\n--- Total cost (infra + labor), USD/mo ---")
print(df_totals.to_string(index=False))

print("\n--- Infra only, USD/mo ---")
print(df_infra_only.to_string(index=False))

print("\nLLM: GPT-4.1 mini pricing (OpenAI).")