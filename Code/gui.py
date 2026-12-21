import os
import threading
import numpy as np
import pandas as pd
import customtkinter as ctk
from tkinter import filedialog, messagebox, ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

import data_handler
import metrics_helper
import proposal_models
from preprocessing import split_dataset, scale_train_test, undersample_benign_train
from stats_helper import calculate_mean, calculate_deviations

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

# Neon Dark Palette
BG_DARK = "#0b0d14"
SIDEBAR_BG = "#111420"
CARD_BG = "#171b29"
CARD_INNER = "#121625"
TABLE_BG = "#0f121d"
TABLE_ALT = "#161b2a"
BORDER_COLOR = "#252b42"
NEON_PURPLE = "#7c3aed"
NEON_PURPLE_GLOW = "#a78bfa"
NEON_CYAN = "#00f5d4"
NEON_BLUE = "#38bdf8"
NEON_PINK = "#f472b6"
NEON_AMBER = "#fbbf24"
TEXT_PRIMARY = "#f8fafc"
TEXT_SECONDARY = "#94a3b8"


def fix_label_text(series):
    """Fixes broken CIC-IDS2017 encoding characters."""
    return (
        series.astype(str)
        .str.strip()
        .str.replace("\ufffd", "-", regex=False)
        .str.replace("–", "-", regex=False)
        .str.replace("  ", " ", regex=False)
    )


class MLProjectApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("IDS Dashboard")
        self.geometry("1400x840")
        self.minsize(1180, 740)
        self.configure(fg_color=BG_DARK)

        # App State
        self.selected_paths = []
        self.raw_df = None
        self.cleaned_df = None
        self.cleaning_log = None
        self.label_map = None

        # Experiment / Training State
        self.results_history = []
        self.last_feature_names = []
        self.total_runs = 0

        # Canvas Holders
        self.dash_canvas = None
        self.dash_chart_placeholder = None
        self.step4_plot_canvas = None
        self.step4_cm_canvas = None
        self.final_dist_canvas = None
        self.final_imp_canvas = None

        self.setup_modern_table_style()

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0, minsize=245)
        self.grid_columnconfigure(1, weight=1)

        # ---------------- SIDEBAR ----------------
        self.sidebar = ctk.CTkFrame(self, width=245, corner_radius=0, fg_color=SIDEBAR_BG)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        brand_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand_frame.pack(fill="x", padx=20, pady=(26, 8))
        ctk.CTkLabel(brand_frame, text="◈", font=ctk.CTkFont(size=22, weight="bold"), text_color=NEON_CYAN).pack(side="left", padx=(0, 8))

        ctk.CTkLabel(self.sidebar, text="WORKFLOW", font=ctk.CTkFont(size=10, weight="bold"), text_color=NEON_CYAN).pack(pady=(16, 8), padx=22, anchor="w")

        self.nav_buttons = {}
        nav_items = [
            ("dashboard", "  Overview (Raw Data)"),
            ("step1", "  1. Import & Clean Data"),
            ("step2", "  2. Load Cleaned Dataset"),
            ("step3", "  3. Train Models"),
            ("step4", "  4. Evaluation & Diagnostics"),
            ("final_dash", "  5. Final Results Dashboard"),
        ]
        for key, text in nav_items:
            btn = ctk.CTkButton(
                self.sidebar, text=text, anchor="w", height=42, corner_radius=9,
                font=ctk.CTkFont(size=13, weight="bold"), fg_color="transparent",
                text_color=TEXT_SECONDARY, hover_color="#1f253a",
                command=lambda k=key: self.show_frame(k)
            )
            btn.pack(fill="x", padx=12, pady=4)
            self.nav_buttons[key] = btn

        footer = ctk.CTkFrame(self.sidebar, fg_color=CARD_INNER, corner_radius=10, border_width=1, border_color=BORDER_COLOR)
        footer.pack(side="bottom", fill="x", padx=12, pady=18)
        self.status_dot_lbl = ctk.CTkLabel(footer, text="●  System Ready", font=ctk.CTkFont(size=12, weight="bold"), text_color=NEON_CYAN)
        self.status_dot_lbl.pack(anchor="w", padx=12, pady=10)

        # ---------------- MAIN CONTENT ----------------
        self.main_container = ctk.CTkFrame(self, fg_color=BG_DARK, corner_radius=0)
        self.main_container.grid(row=0, column=1, sticky="nsew", padx=22, pady=20)
        self.main_container.grid_rowconfigure(0, weight=1)
        self.main_container.grid_columnconfigure(0, weight=1)

        self.frames = {
            "dashboard": self.build_dashboard_page(),
            "step1": self.build_step1_import_page(),
            "step2": self.build_step2_cleaned_page(),
            "step3": self.build_step3_algo_page(),
            "step4": self.build_step4_eval_page(),
            "final_dash": self.build_final_dashboard_page(),
        }
        self.show_frame("dashboard")

    def setup_modern_table_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Modern.Treeview", background=TABLE_BG, foreground=TEXT_PRIMARY, fieldbackground=TABLE_BG, borderwidth=0, relief="flat", rowheight=28, font=("Segoe UI", 10))
        style.configure("Modern.Treeview.Heading", background="#1b2236", foreground=NEON_CYAN, borderwidth=0, relief="flat", padding=(8, 8), font=("Segoe UI", 10, "bold"))
        style.layout("Modern.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        style.map("Modern.Treeview", background=[("selected", NEON_PURPLE)], foreground=[("selected", "#ffffff")])

    def show_frame(self, page_key):
        for frame in self.frames.values():
            frame.grid_forget()
        for key, btn in self.nav_buttons.items():
            if key == page_key:
                btn.configure(fg_color=NEON_PURPLE, text_color=TEXT_PRIMARY, border_width=1, border_color=NEON_PURPLE_GLOW)
            else:
                btn.configure(fg_color="transparent", text_color=TEXT_SECONDARY, border_width=0)
        self.frames[page_key].grid(row=0, column=0, sticky="nsew")
        if page_key == "final_dash":
            self.refresh_final_dashboard()

    def make_header(self, parent, title, subtitle):
        header = ctk.CTkFrame(parent, fg_color="transparent")
        header.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(header, text=title, font=ctk.CTkFont(size=22, weight="bold"), text_color=TEXT_PRIMARY).pack(anchor="w")
        ctk.CTkLabel(header, text=subtitle, font=ctk.CTkFont(size=12), text_color=TEXT_SECONDARY).pack(anchor="w")

    # ==================== PAGE 0: RAW OVERVIEW DASHBOARD ====================
    def build_dashboard_page(self):
        page = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.make_header(page, "Overview (Raw Data BEFORE Cleaning)", "Executive Ingestion Summary  •  Dataset Quality & Raw Distribution")

        kpi_frame = ctk.CTkFrame(page, fg_color="transparent")
        kpi_frame.pack(fill="x", pady=(0, 14))
        for i in range(4):
            kpi_frame.grid_columnconfigure(i, weight=1)

        self.kpi_labels = {}
        self.kpi_progress = {}
        kpis = [
            ("rows", "RAW ROWS (BEFORE CLEAN)", "---", "Waiting for CSV", NEON_CYAN),
            ("quality", "DATA QUALITY SCORE", "---", "Not cleaned yet", NEON_BLUE),
            ("best_model", "BEST MODEL (MACRO-F1)", "---", "No run yet", NEON_PURPLE_GLOW),
            ("tests", "MODELS TRAINED", "0 Runs", "Status: Ready", NEON_AMBER),
        ]
        for idx, (key, label, val, sub, neon_color) in enumerate(kpis):
            card = ctk.CTkFrame(kpi_frame, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
            card.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 10, 0))

            accent = ctk.CTkFrame(card, fg_color=neon_color, height=4, corner_radius=2)
            accent.pack(fill="x", padx=12, pady=(8, 0))

            body = ctk.CTkFrame(card, fg_color="transparent")
            body.pack(fill="both", expand=True, padx=16, pady=(10, 12))

            ctk.CTkLabel(body, text=label, text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w")
            v_lbl = ctk.CTkLabel(body, text=val, text_color=TEXT_PRIMARY, font=ctk.CTkFont(size=22, weight="bold"))
            v_lbl.pack(anchor="w", pady=(2, 2))
            s_lbl = ctk.CTkLabel(body, text=sub, text_color=neon_color, font=ctk.CTkFont(size=11, weight="bold"))
            s_lbl.pack(anchor="w")

            prog = ctk.CTkProgressBar(body, height=5, progress_color=neon_color, fg_color=CARD_INNER)
            prog.pack(fill="x", pady=(8, 0))
            prog.set(0.0 if key != "tests" else 0.15)

            self.kpi_labels[key] = (v_lbl, s_lbl)
            self.kpi_progress[key] = prog

        self.dash_chart_card = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
        self.dash_chart_card.pack(fill="both", expand=True)
        ctk.CTkLabel(self.dash_chart_card, text="RAW Class Distribution (BEFORE Cleaning)", font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_PRIMARY).pack(anchor="w", padx=18, pady=(14, 8))
        self.dash_chart_container = ctk.CTkFrame(self.dash_chart_card, fg_color=CARD_INNER, corner_radius=8)
        self.dash_chart_container.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        self.dash_chart_placeholder = ctk.CTkLabel(self.dash_chart_container, text="Raw chart will appear after Step 1.", text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=12))
        self.dash_chart_placeholder.pack(expand=True)
        return page

    def update_dashboard_chart(self, raw_df, label_col="Label"):
        if raw_df is None or label_col not in raw_df.columns:
            return
        if self.dash_chart_placeholder:
            self.dash_chart_placeholder.destroy()
            self.dash_chart_placeholder = None
        if self.dash_canvas:
            self.dash_canvas.get_tk_widget().destroy()

        if hasattr(self, "kpi_progress") and self.cleaning_log:
            init_r = max(1, self.cleaning_log.get("initial_rows", 1))
            final_r = self.cleaning_log.get("final_rows", 0)
            self.kpi_progress["rows"].set(min(1.0, final_r / init_r))
            self.kpi_progress["quality"].set(min(1.0, self.cleaning_log.get("data_quality_score", 0) / 100.0))

        fixed_labels = fix_label_text(raw_df[label_col])
        counts = fixed_labels.value_counts().head(8)
        total = max(1, int(counts.sum()))

        fig = Figure(figsize=(8.0, 3.6), dpi=100, facecolor=CARD_INNER)
        ax = fig.add_subplot(111)
        ax.set_facecolor(CARD_INNER)

        colors = [NEON_CYAN if str(lbl).upper() == "BENIGN" else NEON_PURPLE_GLOW for lbl in counts.index]
        bars = ax.bar(list(counts.index), list(counts.values), color=colors, width=0.45, edgecolor=CARD_INNER, linewidth=1.2)

        max_val = max(counts.values) if len(counts) > 0 else 1
        for bar, val in zip(bars, counts.values):
            pct = (val / total) * 100.0
            ax.text(
                bar.get_x() + bar.get_width() / 2, val + (max_val * 0.02),
                f"{val:,}\n({pct:.1f}%)",
                ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold"
            )

        ax.set_ylim(0, max_val * 1.18)
        ax.tick_params(axis="x", colors=TEXT_PRIMARY, labelsize=9, rotation=15)
        ax.tick_params(axis="y", colors=TEXT_SECONDARY, labelsize=8)
        ax.grid(axis="y", linestyle=":", color=BORDER_COLOR, alpha=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(BORDER_COLOR)
        ax.spines["bottom"].set_color(BORDER_COLOR)
        fig.tight_layout()
        self.dash_canvas = FigureCanvasTkAgg(fig, master=self.dash_chart_container)
        self.dash_canvas.draw()
        self.dash_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

    # ==================== PAGE 1: IMPORT & CLEAN ====================
    def build_step1_import_page(self):
        page = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.make_header(page, "Step 1: Import & Clean Data", "Leakage Audit (Drop IDs/IPs/Timestamp)  •  Fix Inf/NaN  •  Remove Duplicates")

        upload_card = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12, height=100, border_width=1.5, border_color=NEON_PURPLE)
        upload_card.pack(fill="x", pady=(0, 14))
        upload_card.pack_propagate(False)
        self.selected_file_label = ctk.CTkLabel(upload_card, text="No CSV files selected", text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=13))
        self.selected_file_label.pack(pady=(16, 8))
        ctk.CTkButton(upload_card, text="Browse CSV Files (Select Multiple)", fg_color=NEON_PURPLE, hover_color="#6d28d9", font=ctk.CTkFont(size=13, weight="bold"), command=self.browse_csv_files).pack()

        bottom = ctk.CTkFrame(page, fg_color="transparent")
        bottom.pack(fill="both", expand=True)
        bottom.grid_columnconfigure(0, weight=0, minsize=295)
        bottom.grid_columnconfigure(1, weight=1)
        bottom.grid_rowconfigure(0, weight=1)

        ctrl = ctk.CTkFrame(bottom, fg_color=CARD_BG, corner_radius=12, width=295, border_width=1, border_color=BORDER_COLOR)
        ctrl.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        ctrl.grid_propagate(False)
        ctk.CTkLabel(ctrl, text="Data Cleaning Controls", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=18, pady=(18, 12))
        ctk.CTkLabel(ctrl, text="Missing Values Strategy:", text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18)
        self.missing_opt = ctk.CTkOptionMenu(ctrl, values=["Drop Rows", "Impute with Median", "Impute with Mean"], fg_color=CARD_INNER, button_color=NEON_PURPLE)
        self.missing_opt.pack(fill="x", padx=18, pady=(6, 14))
        self.dup_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(ctrl, text="Auto-Remove Duplicate Rows", variable=self.dup_var, fg_color=NEON_PURPLE).pack(anchor="w", padx=18, pady=8)
        self.save_log_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(ctrl, text="Save updated.csv + Logs + LabelMap", variable=self.save_log_var, fg_color=NEON_PURPLE).pack(anchor="w", padx=18, pady=8)
        self.clean_btn = ctk.CTkButton(ctrl, text="Run Data Cleaning Pipeline", fg_color=NEON_CYAN, hover_color="#00d6b9", text_color="#000000", font=ctk.CTkFont(size=13, weight="bold"), height=40, command=self.start_cleaning_thread)
        self.clean_btn.pack(fill="x", padx=18, pady=(24, 12))
        self.clean_status_lbl = ctk.CTkLabel(ctrl, text="Status: Idle", text_color=TEXT_SECONDARY, wraplength=255, justify="left", font=ctk.CTkFont(size=12))
        self.clean_status_lbl.pack(anchor="w", padx=18, pady=5)

        prev = ctk.CTkFrame(bottom, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
        prev.grid(row=0, column=1, sticky="nsew")
        ctk.CTkLabel(prev, text="Cleaned Data Preview (First 50 Rows)", font=ctk.CTkFont(size=15, weight="bold"), text_color=TEXT_PRIMARY).pack(anchor="w", padx=16, pady=(14, 8))
        tc = ctk.CTkFrame(prev, fg_color=TABLE_BG, corner_radius=8)
        tc.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        tc.grid_rowconfigure(0, weight=1)
        tc.grid_columnconfigure(0, weight=1)
        self.preview_tree = ttk.Treeview(tc, show="headings", style="Modern.Treeview")
        ys = ctk.CTkScrollbar(tc, orientation="vertical", command=self.preview_tree.yview)
        xs = ctk.CTkScrollbar(tc, orientation="horizontal", command=self.preview_tree.xview)
        self.preview_tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.preview_tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        return page

    def browse_csv_files(self):
        paths = filedialog.askopenfilenames(filetypes=[("CSV Files", "*.csv")])
        if paths:
            self.selected_paths = list(paths)
            self.selected_file_label.configure(text=f"✓  {len(self.selected_paths)} CSV file(s) selected", text_color=NEON_CYAN)

    def start_cleaning_thread(self):
        if not self.selected_paths:
            messagebox.showwarning("No Files", "Please select at least one CSV file first.")
            return
        self.clean_btn.configure(state="disabled", text="Cleaning...")
        threading.Thread(target=self.run_cleaning_pipeline, daemon=True).start()

    def run_cleaning_pipeline(self):
        try:
            raw_df, file_stats = data_handler.load_multiple_csvs(self.selected_paths)
            if "Label" in raw_df.columns:
                raw_df["Label"] = fix_label_text(raw_df["Label"])

            cleaned_df, log, label_map = data_handler.clean_data(
                raw_df.copy(), missing_strategy=self.missing_opt.get(), remove_duplicates=self.dup_var.get(), label_col="Label"
            )
            if "Label" in cleaned_df.columns:
                cleaned_df["Label"] = fix_label_text(cleaned_df["Label"])

            if self.save_log_var.get():
                data_handler.save_cleaned_data(cleaned_df, log, label_map, folder_name="clean_csv", filename="updated.csv")
            self.raw_df, self.cleaned_df, self.cleaning_log, self.label_map = raw_df, cleaned_df, log, label_map
            self.after(0, lambda: self.on_cleaning_done(file_stats, log))
        except Exception as e:
            self.after(0, lambda err=str(e): (self.clean_btn.configure(state="normal", text="Run Data Cleaning Pipeline"), messagebox.showerror("Error", err)))

    def on_cleaning_done(self, file_stats, log):
        self.clean_btn.configure(state="normal", text="Run Data Cleaning Pipeline")
        self.clean_status_lbl.configure(
            text=f"✓ Complete!\nRaw: {log['initial_rows']:,}\nCleaned: {log['final_rows']:,}\nDups Removed: {log['duplicates_removed']:,}",
            text_color=NEON_CYAN
        )
        self.kpi_labels["rows"][0].configure(text=f"{log['initial_rows']:,}")
        self.kpi_labels["rows"][1].configure(text=f"After Clean: {log['final_rows']:,}")
        self.kpi_labels["quality"][0].configure(text=f"{log['data_quality_score']}%")
        self.kpi_labels["quality"][1].configure(text=f"{log['duplicates_removed']:,} dups removed")

        self.update_dashboard_chart(self.raw_df, "Label")

        self.preview_tree.delete(*self.preview_tree.get_children())
        cols = [c for c in self.cleaned_df.columns if c != "_Source_Day"][:12]
        self.preview_tree["columns"] = cols
        for col in cols:
            self.preview_tree.heading(col, text=col)
            self.preview_tree.column(col, width=155, anchor="center", stretch=False)
        for _, row in self.cleaned_df[cols].head(50).iterrows():
            self.preview_tree.insert("", "end", values=list(row))

    # ==================== PAGE 2: LOAD CLEANED DATASET ====================
    def build_step2_cleaned_page(self):
        page = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.make_header(page, "Step 2: Load Cleaned Dataset", "Verify zero nulls and inspect columns before training")

        top_bar = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12, height=62, border_width=1.5, border_color=NEON_CYAN)
        top_bar.pack(fill="x", pady=(0, 14))
        top_bar.pack_propagate(False)
        self.step2_info_lbl = ctk.CTkLabel(top_bar, text="No cleaned dataset loaded yet.", text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=13, weight="bold"))
        self.step2_info_lbl.pack(side="left", padx=18)
        ctk.CTkButton(top_bar, text="Load clean_csv/updated.csv", fg_color=NEON_CYAN, text_color="#000000", font=ctk.CTkFont(size=12, weight="bold"), command=self.load_cleaned_csv_step2).pack(side="right", padx=18)

        tc = ctk.CTkFrame(page, fg_color=TABLE_BG, corner_radius=8)
        tc.pack(fill="both", expand=True)
        tc.grid_rowconfigure(0, weight=1)
        tc.grid_columnconfigure(0, weight=1)
        self.step2_tree = ttk.Treeview(tc, show="headings", style="Modern.Treeview")
        ys = ctk.CTkScrollbar(tc, orientation="vertical", command=self.step2_tree.yview)
        xs = ctk.CTkScrollbar(tc, orientation="horizontal", command=self.step2_tree.xview)
        self.step2_tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.step2_tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        return page

    def load_cleaned_csv_step2(self):
        csv_path = os.path.join(data_handler.get_base_dir(), "clean_csv", "updated.csv")
        if self.cleaned_df is None and os.path.exists(csv_path):
            df = pd.read_csv(csv_path, low_memory=False)
            if "Label" in df.columns:
                df["Label"] = fix_label_text(df["Label"])
            self.cleaned_df = df
        if self.cleaned_df is None:
            messagebox.showwarning("Not Found", "Run Step 1 first.")
            return
        df = self.cleaned_df
        self.step2_info_lbl.configure(text=f"✓ Loaded clean_csv/updated.csv | Rows: {len(df):,} | Cols: {len(df.columns)}", text_color=NEON_CYAN)
        self.step2_tree.delete(*self.step2_tree.get_children())
        cols = [c for c in df.columns if c != "_Source_Day"][:15]
        self.step2_tree["columns"] = cols
        for col in cols:
            self.step2_tree.heading(col, text=col)
            self.step2_tree.column(col, width=155, anchor="center", stretch=False)
        for _, row in df[cols].head(100).iterrows():
            self.step2_tree.insert("", "end", values=list(row))

    # ==================== PAGE 3: TRAIN MODELS ====================
    def build_step3_algo_page(self):
        page = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.make_header(page, "Step 3: Train Models", "Class Imbalance Handling  •  6-Class Grouping  •  Majority Baseline")

        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=0, minsize=345)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        algo_card = ctk.CTkFrame(body, fg_color=CARD_BG, corner_radius=12, width=345, border_width=1.5, border_color=NEON_PURPLE)
        algo_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        algo_card.grid_propagate(False)

        ctk.CTkLabel(algo_card, text="Training & Imbalance Controls", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=18, pady=(14, 8))
        ctk.CTkLabel(algo_card, text="Dataset Split:", text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18)
        self.split_opt = ctk.CTkOptionMenu(algo_card, values=["Split A (70/15/15 Stratified)", "Split A (70/30 Stratified)", "Split B (Friday Holdout)", "Split C (80/20)"], fg_color=CARD_INNER, button_color=NEON_PURPLE)
        self.split_opt.pack(fill="x", padx=18, pady=(3, 8))

        ctk.CTkLabel(algo_card, text="Classification Mode:", text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18)
        self.mode_opt = ctk.CTkOptionMenu(algo_card, values=["Multi-class (All Attacks)", "Binary (Normal vs Attack)"], fg_color=CARD_INNER, button_color=NEON_PURPLE)
        self.mode_opt.pack(fill="x", padx=18, pady=(3, 8))

        ctk.CTkLabel(algo_card, text="Sample Size:", text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=18)
        self.sample_opt = ctk.CTkOptionMenu(algo_card, values=["20,000 rows", "50,000 rows", "100,000 rows", "Full Dataset"], fg_color=CARD_INNER, button_color=NEON_PURPLE)
        self.sample_opt.set("50,000 rows")
        self.sample_opt.pack(fill="x", padx=18, pady=(3, 10))

        ctk.CTkLabel(algo_card, text="Class Balancing:", text_color=NEON_AMBER, font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=18, pady=(2, 4))
        self.rollup_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(algo_card, text="6-Class Attack Grouping", variable=self.rollup_var, progress_color=NEON_CYAN, button_color=NEON_AMBER).pack(anchor="w", padx=18, pady=4)
        self.undersample_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(algo_card, text="Benign Undersampling (Train Only)", variable=self.undersample_var, progress_color=NEON_CYAN, button_color=NEON_AMBER).pack(anchor="w", padx=18, pady=4)

        ctk.CTkLabel(algo_card, text="Select Models:", text_color=NEON_CYAN, font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=18, pady=(8, 4))
        self.algo_vars = {
            "Logistic Regression": ctk.BooleanVar(value=True),
            "Decision Tree": ctk.BooleanVar(value=True),
            "Random Forest": ctk.BooleanVar(value=True),
            "Gradient Boosting": ctk.BooleanVar(value=True),
            "MLP (Neural Network)": ctk.BooleanVar(value=True),
        }
        for name, var in self.algo_vars.items():
            ctk.CTkSwitch(algo_card, text=name, variable=var, progress_color=NEON_PURPLE, button_color=NEON_CYAN).pack(anchor="w", padx=18, pady=4)

        self.train_btn = ctk.CTkButton(algo_card, text="Train Selected Models", fg_color=NEON_PURPLE, hover_color="#6d28d9", font=ctk.CTkFont(size=13, weight="bold"), height=38, command=self.start_training_thread)
        self.train_btn.pack(fill="x", padx=18, pady=(12, 8))
        self.train_status_lbl = ctk.CTkLabel(algo_card, text="Status: Ready.", text_color=TEXT_SECONDARY, wraplength=300, justify="left", font=ctk.CTkFont(size=11))
        self.train_status_lbl.pack(anchor="w", padx=18)

        live_card = ctk.CTkFrame(body, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
        live_card.grid(row=0, column=1, sticky="nsew")
        ctk.CTkLabel(live_card, text="Model Comparison Table", font=ctk.CTkFont(size=15, weight="bold"), text_color=TEXT_PRIMARY).pack(anchor="w", padx=18, pady=(16, 8))
        self.train_progress = ctk.CTkProgressBar(live_card, progress_color=NEON_CYAN, height=10)
        self.train_progress.pack(fill="x", padx=18, pady=(0, 14))
        self.train_progress.set(0)

        tf = ctk.CTkFrame(live_card, fg_color=TABLE_BG, corner_radius=8)
        tf.pack(fill="both", expand=True, padx=18, pady=(0, 12))
        tf.grid_rowconfigure(0, weight=1)
        tf.grid_columnconfigure(0, weight=1)
        cols = ("algo", "macro_f1", "micro_f1", "prec", "rec", "acc", "fpr", "time")
        self.comp_tree = ttk.Treeview(tf, columns=cols, show="headings", style="Modern.Treeview")
        for cid, ctitle, cw in [
            ("algo", "Model", 175), ("macro_f1", "Macro F1 %", 88), ("micro_f1", "Micro F1 %", 82),
            ("prec", "Precision %", 82), ("rec", "Recall %", 78), ("acc", "Accuracy %", 82),
            ("fpr", "Benign FPR %", 92), ("time", "Time (s)", 68)
        ]:
            self.comp_tree.heading(cid, text=ctitle)
            self.comp_tree.column(cid, width=cw, anchor="center", stretch=False)
        self.comp_tree.grid(row=0, column=0, sticky="nsew")

        ctk.CTkButton(live_card, text="Go to Step 4: Evaluation & Diagnostics →", fg_color=NEON_CYAN, text_color="#000000", font=ctk.CTkFont(size=13, weight="bold"), height=40, command=lambda: self.show_frame("step4")).pack(fill="x", padx=18, pady=(0, 16))
        return page

    def _map_to_6_classes(self, label_series):
        def mapper(val):
            s = str(val).strip().lower()
            if s == "benign":
                return "Normal"
            if any(k in s for k in ("dos", "ddos", "hulk", "goldeneye", "slowloris", "slowhttp", "loic", "hoic")):
                return "DoS / DDoS"
            if "portscan" in s or "port scan" in s:
                return "Port scan"
            if "patator" in s or "brute force" in s:
                return "Brute force"
            if "bot" in s:
                return "Botnet"
            return "Other attacks"
        return label_series.apply(mapper)

    def start_training_thread(self):
        selected = [n for n, v in self.algo_vars.items() if v.get()]
        if not selected:
            messagebox.showwarning("No Model", "Toggle ON at least one model.")
            return
        self.train_btn.configure(state="disabled", text="Training...")
        threading.Thread(target=self._run_training_worker, args=(selected,), daemon=True).start()

    def _run_training_worker(self, selected_algos):
        try:
            if self.cleaned_df is None:
                csv_path = os.path.join(data_handler.get_base_dir(), "clean_csv", "updated.csv")
                if not os.path.exists(csv_path):
                    raise ValueError("Please clean your CSV data in Step 1 first.")
                df_load = pd.read_csv(csv_path, low_memory=False)
                if "Label" in df_load.columns:
                    df_load["Label"] = fix_label_text(df_load["Label"])
                self.cleaned_df = df_load

            df = self.cleaned_df.copy()
            df["Label"] = fix_label_text(df["Label"])

            if self.rollup_var.get() and not self.mode_opt.get().startswith("Binary"):
                df["Label"] = self._map_to_6_classes(df["Label"])

            vc = df["Label"].value_counts()
            df = df[df["Label"].isin(vc[vc >= 2].index)]

            sample_map = {"20,000 rows": 20000, "50,000 rows": 50000, "100,000 rows": 100000, "Full Dataset": None}
            n_sample = sample_map.get(self.sample_opt.get(), 50000)
            if n_sample and len(df) > n_sample:
                test_frac = 1.0 - (n_sample / len(df))
                df, _, _, _ = split_dataset(df, df["Label"], test_size=test_frac, seed=42, stratify=True)

            vc2 = df["Label"].value_counts()
            df = df[df["Label"].isin(vc2[vc2 >= 2].index)]

            is_binary = self.mode_opt.get().startswith("Binary")
            if is_binary:
                y = np.where(df["Label"].str.upper().isin(["BENIGN", "NORMAL"]), 0, 1)
                class_names = ["Normal", "Attack"]
            else:
                class_names = sorted(df["Label"].unique())
                y = df["Label"].map({c: i for i, c in enumerate(class_names)}).values

            X_df = df.drop(columns=["Label", "_Source_Day"], errors="ignore").select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            feature_names = list(X_df.columns)
            self.last_feature_names = feature_names

            # Delegated to preprocessing.py
            split_choice = self.split_opt.get()
            if "Friday" in split_choice and "_Source_Day" in df.columns and (df["_Source_Day"] == "Friday").any():
                train_mask = df["_Source_Day"].values != "Friday"
                test_mask = df["_Source_Day"].values == "Friday"
                X_train, X_test = X_df.values[train_mask], X_df.values[test_mask]
                y_train, y_test = y[train_mask], y[test_mask]
                if len(X_train) == 0 or len(X_test) == 0:
                    raise ValueError("Friday Holdout requires both Friday and non-Friday CSV files loaded in Step 1.")
            else:
                if "70/15/15" in split_choice:
                    X_train, X_temp, y_train, y_temp = split_dataset(X_df.values, y, test_size=0.30, seed=42, stratify=True)
                    X_val, X_test, y_val, y_test = split_dataset(X_temp, y_temp, test_size=0.50, seed=42, stratify=True)
                else:
                    test_size = 0.30 if "70/30" in split_choice else 0.20
                    X_train, X_test, y_train, y_test = split_dataset(X_df.values, y, test_size=test_size, seed=42, stratify=True)

            X_test_raw = X_test.copy()

            normal_idx = next((i for i, c in enumerate(class_names) if c.upper() in ("BENIGN", "NORMAL")), 0)
            y_pred_base = np.full_like(y_test, fill_value=normal_idx)
            m_base = metrics_helper.evaluate_predictions(y_test, y_pred_base)
            base_entry = {
                "key": f"Majority Baseline | {'Bin' if is_binary else '6-Cls' if self.rollup_var.get() else 'Multi'}",
                "algo": "Majority Baseline (Normal)",
                "is_binary": is_binary,
                "class_names": class_names,
                "metrics": m_base,
                "fpr": 0.0,
                "train_time": 0.0,
                "y_test": y_test,
                "y_pred": y_pred_base,
                "sample_X": X_test_raw[:min(len(y_test), 2000)],
                "sample_y_pred": y_pred_base[:min(len(y_test), 2000)],
                "feature_names": feature_names,
                "top_feats": feature_names[:10],
                "top_imps": [0.0] * min(10, len(feature_names)),
            }
            self.results_history.append(base_entry)
            self.total_runs += 1
            self.after(0, lambda r=base_entry: self._append_result_row(r))

            # Delegated to preprocessing.py (Train-only undersampling & Min-Max scaling)
            if self.undersample_var.get():
                X_train, y_train = undersample_benign_train(X_train, y_train, normal_label=normal_idx, seed=42)

            X_train, X_test, scaler = scale_train_test(X_train, X_test)

            total = len(selected_algos)
            for idx, algo_name in enumerate(selected_algos):
                self.after(0, lambda n=algo_name, i=idx: (self.train_progress.set((i + 0.2) / total), self.train_status_lbl.configure(text=f"Training ({i+1}/{total}): {n}...", text_color=NEON_CYAN)))
                y_pred, model, elapsed = proposal_models.run_model(algo_name, X_train, X_test, y_train, y_test, seed=42)
                metrics = metrics_helper.evaluate_predictions(y_test, y_pred)

                y_t_bin = np.array([0 if class_names[i].upper() in ("BENIGN", "NORMAL") else 1 for i in y_test])
                y_p_bin = np.array([0 if class_names[i].upper() in ("BENIGN", "NORMAL") else 1 for i in y_pred])
                cm_bin = confusion_matrix(y_t_bin, y_p_bin, labels=[1, 0])
                fp, tn = cm_bin[1, 0], cm_bin[1, 1]
                fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0

                top_feats, top_imps = proposal_models.get_feature_importance(model, X_test, y_test, feature_names, top_n=10)

                rng = np.random.default_rng(42)
                s_idx = rng.choice(len(y_test), size=min(len(y_test), 2000), replace=False)

                entry = {
                    "key": f"{algo_name} | {'Bin' if is_binary else '6-Cls' if self.rollup_var.get() else 'Multi'}",
                    "algo": algo_name,
                    "is_binary": is_binary,
                    "class_names": class_names,
                    "metrics": metrics,
                    "fpr": round(fpr, 2),
                    "train_time": elapsed,
                    "y_test": y_test,
                    "y_pred": y_pred,
                    "sample_X": X_test_raw[s_idx],
                    "sample_y_pred": y_pred[s_idx],
                    "feature_names": feature_names,
                    "top_feats": top_feats,
                    "top_imps": top_imps,
                }
                self.results_history.append(entry)
                self.total_runs += 1
                self.after(0, lambda r=entry: self._append_result_row(r))

            self.after(0, self._on_training_complete)
        except Exception as e:
            self.after(0, lambda err=str(e): (self.train_btn.configure(state="normal", text="Train Selected Models"), messagebox.showerror("Training Error", err)))

    def _append_result_row(self, r):
        m = r["metrics"]
        self.comp_tree.insert("", "end", values=(r["algo"], f"{m['macro_f1']:.2f}", f"{m['micro_f1']:.2f}", f"{m['precision']:.2f}", f"{m['recall']:.2f}", f"{m['accuracy']:.2f}", f"{r['fpr']:.2f}", f"{r['train_time']:.2f}"))
        best = max(self.results_history, key=lambda x: x["metrics"]["macro_f1"])
        self.kpi_labels["best_model"][0].configure(text=best["algo"])
        self.kpi_labels["best_model"][1].configure(text=f"Macro-F1: {best['metrics']['macro_f1']:.2f}%")
        self.kpi_labels["tests"][0].configure(text=f"{self.total_runs} Runs")
        if hasattr(self, "kpi_progress"):
            self.kpi_progress["best_model"].set(best["metrics"]["macro_f1"] / 100.0)
            self.kpi_progress["tests"].set(min(1.0, self.total_runs / 6.0))

    def _on_training_complete(self):
        self.train_btn.configure(state="normal", text="Train Selected Models")
        self.train_progress.set(1.0)
        self.train_status_lbl.configure(text="✓ All selected models finished.", text_color=NEON_CYAN)
        self._refresh_step4_selectors()

    # ==================== PAGE 4: EVALUATION & DIAGNOSTICS ====================
    def build_step4_eval_page(self):
        page = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.make_header(page, "Step 4: Evaluation & Diagnostics", "Metrics  •  Per-Class Breakdown  •  Statistical Summary  •  Decision Boundaries")

        ctrl_bar = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12, border_width=1.5, border_color=NEON_PURPLE)
        ctrl_bar.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(ctrl_bar, text="Model:", text_color=TEXT_SECONDARY).pack(side="left", padx=(12, 4), pady=8)
        self.eval_model_opt = ctk.CTkOptionMenu(ctrl_bar, values=["No runs yet"], width=220, fg_color=CARD_INNER, button_color=NEON_PURPLE, command=lambda _: self.render_step4_view())
        self.eval_model_opt.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(ctrl_bar, text="X:", text_color=TEXT_SECONDARY).pack(side="left", padx=(2, 3))
        self.x_axis_opt = ctk.CTkOptionMenu(ctrl_bar, values=["-"], width=160, fg_color=CARD_INNER, button_color=NEON_CYAN, command=lambda _: self.render_step4_view())
        self.x_axis_opt.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(ctrl_bar, text="Y:", text_color=TEXT_SECONDARY).pack(side="left", padx=(2, 3))
        self.y_axis_opt = ctk.CTkOptionMenu(ctrl_bar, values=["-"], width=160, fg_color=CARD_INNER, button_color=NEON_CYAN, command=lambda _: self.render_step4_view())
        self.y_axis_opt.pack(side="left", padx=(0, 8))

        self.graph_type_opt = ctk.CTkOptionMenu(ctrl_bar, values=["Decision Boundary", "Feature Importance"], width=160, fg_color=CARD_INNER, button_color=NEON_PURPLE, command=lambda _: self.render_step4_view())
        self.graph_type_opt.pack(side="left", padx=(0, 8))

        ctk.CTkButton(ctrl_bar, text="Refresh", fg_color=NEON_CYAN, text_color="#000000", font=ctk.CTkFont(size=12, weight="bold"), command=self.render_step4_view).pack(side="right", padx=12)

        formulas_bar = ctk.CTkFrame(page, fg_color="transparent")
        formulas_bar.pack(fill="x", pady=(0, 8))
        for i in range(6):
            formulas_bar.grid_columnconfigure(i, weight=1)

        self.formula_val_lbls = {}
        formula_defs = [
            ("precision", "Precision", "TP / (TP + FP)", NEON_CYAN),
            ("recall", "Recall", "TP / (TP + FN)", NEON_BLUE),
            ("f1", "F1-Score", "2·(P·R) / (P + R)", NEON_PURPLE_GLOW),
            ("macro_f1", "Macro-F1", "(1/N) · Σ F1ᵢ", NEON_AMBER),
            ("micro_f1", "Micro-F1", "ΣTP / (ΣTP+½(ΣFP+ΣFN))", "#4ade80"),
            ("fpr", "Benign FPR", "FP / (FP + TN)", NEON_PINK),
        ]
        for idx, (key, title, rule_txt, color) in enumerate(formula_defs):
            card = ctk.CTkFrame(formulas_bar, fg_color=CARD_BG, corner_radius=12, border_width=1.5, border_color=color)
            card.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 6, 0))
            badge = ctk.CTkFrame(card, fg_color=CARD_INNER, corner_radius=6, border_width=1, border_color=color)
            badge.pack(anchor="w", padx=10, pady=(7, 2))
            ctk.CTkLabel(badge, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color=color).pack(padx=6, pady=1)
            v_lbl = ctk.CTkLabel(card, text="---%", font=ctk.CTkFont(size=15, weight="bold"), text_color=TEXT_PRIMARY)
            v_lbl.pack(anchor="w", padx=10)
            self.formula_val_lbls[key] = v_lbl
            ctk.CTkLabel(card, text=rule_txt, font=ctk.CTkFont(family="Consolas", size=10), text_color=TEXT_SECONDARY).pack(anchor="w", padx=10, pady=(0, 7))

        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        left_card = ctk.CTkFrame(body, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ctk.CTkLabel(left_card, text="Per-Class Metrics", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=14, pady=(10, 4))
        self.per_class_tree = ttk.Treeview(left_card, columns=("cls", "prec", "rec", "f1"), show="headings", style="Modern.Treeview", height=5)
        for cid, ctxt, cw in [("cls", "Class", 150), ("prec", "Precision %", 90), ("rec", "Recall %", 90), ("f1", "F1 Score %", 90)]:
            self.per_class_tree.heading(cid, text=ctxt)
            self.per_class_tree.column(cid, width=cw, anchor="center")
        self.per_class_tree.pack(fill="x", padx=14, pady=(0, 6))

        ctk.CTkLabel(left_card, text="Statistical Summary: X, Mean (X̄), Residuals (X - X̄), Y vs Ŷ", font=ctk.CTkFont(size=13, weight="bold"), text_color=NEON_CYAN).pack(anchor="w", padx=14, pady=(4, 2))
        self.math_summary_lbl = ctk.CTkLabel(left_card, text="X̄ = ---  |  Ȳ = ---", text_color=NEON_AMBER, font=ctk.CTkFont(size=11, weight="bold"))
        self.math_summary_lbl.pack(anchor="w", padx=14, pady=(0, 4))

        m_cols = ("idx", "x_val", "x_dev", "y_true", "y_hat", "status")
        self.math_tree = ttk.Treeview(left_card, columns=m_cols, show="headings", style="Modern.Treeview", height=8)
        for cid, ctxt, cw in [
            ("idx", "#", 38), ("x_val", "X", 85), ("x_dev", "X - X̄", 85),
            ("y_true", "Y (True)", 78), ("y_hat", "Ŷ (Pred)", 78), ("status", "Residual", 82)
        ]:
            self.math_tree.heading(cid, text=ctxt)
            self.math_tree.column(cid, width=cw, anchor="center")
        self.math_tree.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        right_col = ctk.CTkFrame(body, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.grid_rowconfigure(0, weight=1)
        right_col.grid_rowconfigure(1, weight=1)
        right_col.grid_columnconfigure(0, weight=1)

        imp_card = ctk.CTkFrame(right_col, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=NEON_CYAN)
        imp_card.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        self.plot_title_lbl = ctk.CTkLabel(imp_card, text="Decision Boundary", font=ctk.CTkFont(size=13, weight="bold"))
        self.plot_title_lbl.pack(anchor="w", padx=14, pady=(6, 2))
        self.step4_plot_container = ctk.CTkFrame(imp_card, fg_color=TABLE_BG, corner_radius=8)
        self.step4_plot_container.pack(fill="both", expand=True, padx=14, pady=(0, 8))

        cm_card = ctk.CTkFrame(right_col, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=NEON_PURPLE)
        cm_card.grid(row=1, column=0, sticky="nsew")
        ctk.CTkLabel(cm_card, text="Confusion Matrix (Attack vs Normal)", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=14, pady=(6, 2))
        self.step4_cm_container = ctk.CTkFrame(cm_card, fg_color=TABLE_BG, corner_radius=8)
        self.step4_cm_container.pack(fill="both", expand=True, padx=14, pady=(0, 8))
        return page

    def _refresh_step4_selectors(self):
        if not self.results_history:
            return
        keys = [r["key"] for r in self.results_history]
        self.eval_model_opt.configure(values=keys)
        self.eval_model_opt.set(keys[-1])

        preferred = [
            "Destination Port",
            "Flow Duration",
            "Total Fwd Packets",
            "Flow Bytes/s",
            "Flow Packets/s",
            "Packet Length Mean",
            "Bwd Packet Length Std",
            "Flow IAT Mean",
            "Init_Win_bytes_forward",
            "Init_Win_bytes_backward",
        ]
        top_feats = [f for f in preferred if f in self.last_feature_names][:8]
        if len(top_feats) < 2:
            latest = self.results_history[-1]
            top_feats = (latest.get("top_feats") or self.last_feature_names)[:8]

        if top_feats:
            self.x_axis_opt.configure(values=top_feats)
            self.y_axis_opt.configure(values=top_feats)
            self.x_axis_opt.set(top_feats[0])
            self.y_axis_opt.set(top_feats[1] if len(top_feats) > 1 else top_feats[0])
        self.render_step4_view()

    def render_step4_view(self):
        if not self.results_history:
            return
        res = next((r for r in self.results_history if r["key"] == self.eval_model_opt.get()), self.results_history[-1])

        if hasattr(self, "formula_val_lbls"):
            m = res["metrics"]
            p_v, r_v = m["precision"], m["recall"]
            f1_v = (2 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0
            self.formula_val_lbls["precision"].configure(text=f"{p_v:.2f}%")
            self.formula_val_lbls["recall"].configure(text=f"{r_v:.2f}%")
            self.formula_val_lbls["f1"].configure(text=f"{f1_v:.2f}%")
            self.formula_val_lbls["macro_f1"].configure(text=f"{m['macro_f1']:.2f}%")
            self.formula_val_lbls["micro_f1"].configure(text=f"{m['micro_f1']:.2f}%")
            self.formula_val_lbls["fpr"].configure(text=f"{res['fpr']:.2f}%")

        self.per_class_tree.delete(*self.per_class_tree.get_children())
        labels_present = sorted(np.unique(res["y_test"]))
        p_arr = precision_score(res["y_test"], res["y_pred"], labels=labels_present, average=None, zero_division=0) * 100
        r_arr = recall_score(res["y_test"], res["y_pred"], labels=labels_present, average=None, zero_division=0) * 100
        f_arr = f1_score(res["y_test"], res["y_pred"], labels=labels_present, average=None, zero_division=0) * 100
        for idx, cls in enumerate(labels_present):
            cname = res["class_names"][cls] if cls < len(res["class_names"]) else str(cls)
            self.per_class_tree.insert("", "end", values=(cname, f"{p_arr[idx]:.2f}%", f"{r_arr[idx]:.2f}%", f"{f_arr[idx]:.2f}%"))

        # Delegated to preprocessing.py & stats_helper.py
        if hasattr(self, "math_tree"):
            self.math_tree.delete(*self.math_tree.get_children())
            feats = res["feature_names"]
            xn = self.x_axis_opt.get()
            xi = feats.index(xn) if xn in feats else 0
            X_col_raw = res["sample_X"][:, xi].reshape(-1, 1)
            X_col, _, _ = scale_train_test(X_col_raw, X_col_raw)
            X_col = X_col.ravel()
            y_true_s = res["y_test"][:len(X_col)]
            y_pred_s = res["sample_y_pred"]

            x_dev_arr, x_bar = calculate_deviations(X_col)
            y_bar = calculate_mean(y_true_s)
            self.math_summary_lbl.configure(text=f"{xn} (Min-Max):  X̄ = {x_bar:.4f}   |   Ȳ = {y_bar:.4f}")
            for i in range(min(30, len(X_col))):
                xv = float(X_col[i])
                x_dev = float(x_dev_arr[i])
                yt = int(y_true_s[i])
                yp = int(y_pred_s[i])
                match_txt = "0 (OK)" if yt == yp else f"{yt - yp}"
                self.math_tree.insert("", "end", values=(i + 1, f"{xv:.4f}", f"{x_dev:+.4f}", yt, yp, match_txt))

        if self.step4_plot_canvas:
            self.step4_plot_canvas.get_tk_widget().destroy()

        fig = Figure(figsize=(5.5, 2.45), dpi=100, facecolor=TABLE_BG)
        ax = fig.add_subplot(111)
        ax.set_facecolor(TABLE_BG)

        mode = self.graph_type_opt.get()
        algo = res["algo"]

        if mode == "Feature Importance":
            self.plot_title_lbl.configure(text=f"{algo} — Top 10 Feature Importance")
            ax.barh(res["top_feats"][::-1], res["top_imps"][::-1], color=NEON_CYAN)
            ax.tick_params(colors=TEXT_PRIMARY, labelsize=8)
        else:
            feats = res["feature_names"]
            xn, yn = self.x_axis_opt.get(), self.y_axis_opt.get()
            xi = feats.index(xn) if xn in feats else 0
            yi = feats.index(yn) if yn in feats else min(1, len(feats) - 1)

            X_all = res["sample_X"][:, [xi, yi]].astype(float)
            y_all = res["sample_y_pred"]

            rng = np.random.default_rng(42)
            keep_idx = []
            for cls in np.unique(y_all):
                c_pos = np.where(y_all == cls)[0]
                take = min(40, len(c_pos))
                keep_idx.extend(rng.choice(c_pos, size=take, replace=False))
            keep_idx = np.array(keep_idx)

            X_s = np.maximum(0.0, X_all[keep_idx].copy())
            y_p = y_all[keep_idx]

            X_log = np.log1p(X_s)
            X_2d, _, _ = scale_train_test(X_log, X_log)

            uniq_cls = np.unique(y_p)
            xx, yy = np.meshgrid(np.linspace(-0.04, 1.04, 160), np.linspace(-0.04, 1.04, 160))
            grid = np.c_[xx.ravel(), yy.ravel()]

            if len(uniq_cls) >= 2:
                if algo == "Logistic Regression":
                    clf_2d = LogisticRegression(class_weight="balanced")
                    clf_2d.fit(X_2d, y_p)
                    Z = clf_2d.predict(grid).reshape(xx.shape)
                    ax.contourf(xx, yy, Z, alpha=0.14, cmap="cool")
                    ax.contour(xx, yy, Z, colors="#ffffff", linewidths=1.3, alpha=0.85)
                    self.plot_title_lbl.configure(text=f"Logistic Regression — Linear Boundary ({xn} vs {yn})")
                elif algo == "Decision Tree":
                    clf_2d = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42)
                    clf_2d.fit(X_2d, y_p)
                    Z = clf_2d.predict(grid).reshape(xx.shape)
                    ax.contourf(xx, yy, Z, alpha=0.14, cmap="cool")
                    ax.contour(xx, yy, Z, colors=NEON_AMBER, linewidths=1.2, linestyles="--", alpha=0.85)
                    self.plot_title_lbl.configure(text=f"Decision Tree — Threshold Splits ({xn} vs {yn})")
                elif algo == "Random Forest":
                    clf_2d = RandomForestClassifier(n_estimators=50, max_depth=6, class_weight="balanced", random_state=42)
                    clf_2d.fit(X_2d, y_p)
                    Z = clf_2d.predict(grid).reshape(xx.shape)
                    ax.contourf(xx, yy, Z, alpha=0.14, cmap="cool")
                    ax.contour(xx, yy, Z, colors=NEON_CYAN, linewidths=1.1, alpha=0.8)
                    self.plot_title_lbl.configure(text=f"Random Forest — Decision Regions ({xn} vs {yn})")
                elif algo == "Gradient Boosting":
                    clf_2d = HistGradientBoostingClassifier(max_iter=45, max_depth=4, random_state=42)
                    clf_2d.fit(X_2d, y_p)
                    Z = clf_2d.predict(grid).reshape(xx.shape)
                    ax.contourf(xx, yy, Z, alpha=0.14, cmap="cool")
                    ax.contour(xx, yy, Z, colors=NEON_PINK, linewidths=1.1, alpha=0.8)
                    self.plot_title_lbl.configure(text=f"Gradient Boosting — Decision Regions ({xn} vs {yn})")
                else:
                    clf_2d = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=150, random_state=42)
                    clf_2d.fit(X_2d, y_p)
                    Z = clf_2d.predict(grid).reshape(xx.shape)
                    ax.contourf(xx, yy, Z, alpha=0.14, cmap="cool")
                    ax.contour(xx, yy, Z, colors=NEON_PURPLE_GLOW, linewidths=1.1, alpha=0.8)
                    self.plot_title_lbl.configure(text=f"{algo} — Decision Boundary ({xn} vs {yn})")

            palette = [NEON_CYAN, NEON_PINK, NEON_AMBER, NEON_BLUE, NEON_PURPLE_GLOW, "#4ade80"]
            for ci, cls in enumerate(uniq_cls[:6]):
                mask = y_p == cls
                cname = res["class_names"][cls] if cls < len(res["class_names"]) else str(cls)
                ax.scatter(
                    X_2d[mask, 0], X_2d[mask, 1],
                    s=38, alpha=0.92,
                    color=palette[ci % len(palette)],
                    edgecolors="#0b0d14", linewidths=0.6,
                    label=cname, zorder=5
                )

            ax.set_xlim(-0.04, 1.04)
            ax.set_ylim(-0.04, 1.04)
            ax.set_xlabel(f"{xn} (log-scaled)", color=TEXT_SECONDARY, fontsize=8)
            ax.set_ylabel(f"{yn} (log-scaled)", color=TEXT_SECONDARY, fontsize=8)
            ax.grid(True, linestyle=":", color=BORDER_COLOR, alpha=0.6)
            ax.legend(
                loc="upper left", bbox_to_anchor=(1.01, 1.0),
                fontsize=7, facecolor=CARD_BG, edgecolor=BORDER_COLOR,
                labelcolor=TEXT_PRIMARY, frameon=True
            )
            ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)

        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        self.step4_plot_canvas = FigureCanvasTkAgg(fig, master=self.step4_plot_container)
        self.step4_plot_canvas.draw()
        self.step4_plot_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        if self.step4_cm_canvas:
            self.step4_cm_canvas.get_tk_widget().destroy()
        y_t_bin = np.array([0 if res["class_names"][i].upper() in ("BENIGN", "NORMAL") else 1 for i in res["y_test"]])
        y_p_bin = np.array([0 if res["class_names"][i].upper() in ("BENIGN", "NORMAL") else 1 for i in res["y_pred"]])
        cm = confusion_matrix(y_t_bin, y_p_bin, labels=[1, 0])
        tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

        fig2 = Figure(figsize=(5.2, 1.95), dpi=100, facecolor=TABLE_BG)
        ax2 = fig2.add_subplot(111)
        ax2.set_facecolor(TABLE_BG)
        for x, y, bg, txt in [
            (0, 1, "#bbf7d0", f"TP\nAttack Caught\n{tp:,}"),
            (1, 1, "#fecaca", f"FN\nMissed Attack\n{fn:,}"),
            (0, 0, "#fecaca", f"FP\nFalse Alarm\n{fp:,}"),
            (1, 0, "#bbf7d0", f"TN\nNormal Ignored\n{tn:,}"),
        ]:
            ax2.add_patch(Rectangle((x, y), 1, 1, facecolor=bg, edgecolor="#94a3b8", linewidth=1.2))
            ax2.text(x + 0.5, y + 0.5, txt, ha="center", va="center", color="#1e293b", fontsize=9, fontweight="bold")
        ax2.set_xlim(0, 2)
        ax2.set_ylim(0, 2)
        ax2.set_xticks([0.5, 1.5])
        ax2.set_xticklabels(["Attack", "Normal"], color=TEXT_PRIMARY, fontsize=9, fontweight="bold")
        ax2.xaxis.tick_top()
        ax2.set_yticks([0.5, 1.5])
        ax2.set_yticklabels(["Normal", "Attack"], color=TEXT_PRIMARY, fontsize=9, fontweight="bold")
        for sp in ax2.spines.values():
            sp.set_visible(False)
        ax2.tick_params(length=0)
        fig2.tight_layout()
        self.step4_cm_canvas = FigureCanvasTkAgg(fig2, master=self.step4_cm_container)
        self.step4_cm_canvas.draw()
        self.step4_cm_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

    # ==================== PAGE 5: FINAL RESULTS DASHBOARD ====================
    def build_final_dashboard_page(self):
        page = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.make_header(page, "5. Final Results Dashboard", "Executive Summary  •  Post-Training Model Insights & Leaderboard")

        kpi_frame = ctk.CTkFrame(page, fg_color="transparent")
        kpi_frame.pack(fill="x", pady=(0, 12))
        for i in range(4):
            kpi_frame.grid_columnconfigure(i, weight=1)

        self.final_kpi_widgets = {}
        kpi_defs = [
            ("total", "TOTAL TESTED FLOWS", "Evaluation Sample", NEON_BLUE),
            ("benign", "PREDICTED NORMAL", "Clean Traffic Rate", NEON_CYAN),
            ("attacks", "PREDICTED ATTACKS", "Threat Detection Rate", NEON_PINK),
            ("best", "CHAMPION MODEL", "Highest Macro-F1", NEON_AMBER),
        ]
        for idx, (k, title, sub, col) in enumerate(kpi_defs):
            card = ctk.CTkFrame(kpi_frame, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
            card.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 10, 0))

            accent = ctk.CTkFrame(card, fg_color=col, height=4, corner_radius=2)
            accent.pack(fill="x", padx=12, pady=(8, 0))

            body = ctk.CTkFrame(card, fg_color="transparent")
            body.pack(fill="both", expand=True, padx=16, pady=(10, 12))

            ctk.CTkLabel(body, text=title, text_color=TEXT_SECONDARY, font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w")
            v_lbl = ctk.CTkLabel(body, text="---", text_color=TEXT_PRIMARY, font=ctk.CTkFont(size=22, weight="bold"))
            v_lbl.pack(anchor="w", pady=(2, 2))
            s_lbl = ctk.CTkLabel(body, text=sub, text_color=col, font=ctk.CTkFont(size=11, weight="bold"))
            s_lbl.pack(anchor="w")

            prog = ctk.CTkProgressBar(body, height=5, progress_color=col, fg_color=CARD_INNER)
            prog.pack(fill="x", pady=(8, 0))
            prog.set(0)

            self.final_kpi_widgets[k] = (v_lbl, s_lbl, prog)

        charts_split = ctk.CTkFrame(page, fg_color="transparent")
        charts_split.pack(fill="both", expand=True, pady=(0, 12))
        charts_split.grid_columnconfigure(0, weight=5)
        charts_split.grid_columnconfigure(1, weight=6)
        charts_split.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(charts_split, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ctk.CTkLabel(left, text="Traffic Prediction Breakdown (Donut)", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_PRIMARY).pack(anchor="w", padx=16, pady=(12, 2))
        self.final_dist_container = ctk.CTkFrame(left, fg_color=CARD_INNER, corner_radius=10)
        self.final_dist_container.pack(fill="both", expand=True, padx=14, pady=(4, 14))

        right = ctk.CTkFrame(charts_split, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
        right.grid(row=0, column=1, sticky="nsew")
        ctk.CTkLabel(right, text="Top 10 Attack-Detecting Features (Best Model)", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_PRIMARY).pack(anchor="w", padx=16, pady=(12, 2))
        self.final_imp_container = ctk.CTkFrame(right, fg_color=CARD_INNER, corner_radius=10)
        self.final_imp_container.pack(fill="both", expand=True, padx=14, pady=(4, 14))

        lb_card = ctk.CTkFrame(page, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR, height=165)
        lb_card.pack(fill="x")
        lb_card.pack_propagate(False)
        ctk.CTkLabel(lb_card, text="Model Leaderboard", font=ctk.CTkFont(size=13, weight="bold"), text_color=NEON_CYAN).pack(anchor="w", padx=16, pady=(10, 6))

        lb_frame = ctk.CTkFrame(lb_card, fg_color=TABLE_BG, corner_radius=8)
        lb_frame.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        lb_cols = ("rank", "model", "macro_f1", "acc", "prec", "rec", "fpr", "time")
        self.final_lb_tree = ttk.Treeview(lb_frame, columns=lb_cols, show="headings", style="Modern.Treeview", height=4)
        for cid, ctitle, cw in [
            ("rank", "Rank", 55), ("model", "Model", 210), ("macro_f1", "Macro-F1 %", 100),
            ("acc", "Accuracy %", 100), ("prec", "Precision %", 100), ("rec", "Recall %", 100),
            ("fpr", "Benign FPR %", 100), ("time", "Time (s)", 80)
        ]:
            self.final_lb_tree.heading(cid, text=ctitle)
            self.final_lb_tree.column(cid, width=cw, anchor="center")
        self.final_lb_tree.pack(fill="both", expand=True)

        return page

    def refresh_final_dashboard(self):
        if not self.results_history:
            self.final_kpi_widgets["total"][0].configure(text="No Runs")
            self.final_kpi_widgets["benign"][0].configure(text="---")
            self.final_kpi_widgets["attacks"][0].configure(text="---")
            self.final_kpi_widgets["best"][0].configure(text="Train First")
            return

        ranked = sorted(self.results_history, key=lambda x: x["metrics"]["macro_f1"], reverse=True)
        best = ranked[0]
        y_pred = best["y_pred"]
        class_names = best["class_names"]

        total = len(y_pred)
        normal_idx = next((i for i, c in enumerate(class_names) if c.upper() in ("BENIGN", "NORMAL")), -1)
        benign_pred = int((y_pred == normal_idx).sum()) if normal_idx != -1 else 0
        attacks_pred = total - benign_pred
        b_pct = benign_pred / total if total else 0
        a_pct = attacks_pred / total if total else 0

        self.final_kpi_widgets["total"][0].configure(text=f"{total:,}")
        self.final_kpi_widgets["total"][1].configure(text="100% of test split")
        self.final_kpi_widgets["total"][2].set(1.0)

        self.final_kpi_widgets["benign"][0].configure(text=f"{benign_pred:,}")
        self.final_kpi_widgets["benign"][1].configure(text=f"{b_pct*100:.1f}% of traffic")
        self.final_kpi_widgets["benign"][2].set(b_pct)

        self.final_kpi_widgets["attacks"][0].configure(text=f"{attacks_pred:,}")
        self.final_kpi_widgets["attacks"][1].configure(text=f"{a_pct*100:.1f}% flagged threats")
        self.final_kpi_widgets["attacks"][2].set(a_pct)

        self.final_kpi_widgets["best"][0].configure(text=f"{best['algo']}")
        self.final_kpi_widgets["best"][1].configure(text=f"F1: {best['metrics']['macro_f1']:.2f}%  |  FPR: {best['fpr']:.2f}%")
        self.final_kpi_widgets["best"][2].set(best["metrics"]["macro_f1"] / 100.0)

        if self.final_dist_canvas:
            self.final_dist_canvas.get_tk_widget().destroy()

        uniq, cnts = np.unique(y_pred, return_counts=True)
        names = [class_names[i] if i < len(class_names) else str(i) for i in uniq]
        order = np.argsort(cnts)[::-1]
        names = [names[i] for i in order]
        cnts = [int(cnts[i]) for i in order]

        palette = [NEON_CYAN, NEON_PINK, NEON_AMBER, NEON_BLUE, NEON_PURPLE_GLOW, "#4ade80"]
        colors = [NEON_CYAN if str(c).upper() in ("BENIGN", "NORMAL") else palette[(idx % (len(palette)-1)) + 1] for idx, c in enumerate(names)]

        fig = Figure(figsize=(4.8, 2.7), dpi=100, facecolor=CARD_INNER)
        ax = fig.add_subplot(111)
        ax.set_facecolor(CARD_INNER)

        wedges, _ = ax.pie(
            cnts, colors=colors, startangle=90, counterclock=False,
            wedgeprops=dict(width=0.38, edgecolor=CARD_INNER, linewidth=2.5)
        )
        ax.text(0, 0.08, f"{total:,}", ha="center", va="center", color=TEXT_PRIMARY, fontsize=15, fontweight="bold")
        ax.text(0, -0.16, "Total Flows", ha="center", va="center", color=TEXT_SECONDARY, fontsize=8)

        legend_labels = [f"{n} — {c:,} ({c/total*100:.1f}%)" for n, c in zip(names, cnts)]
        ax.legend(
            wedges, legend_labels, loc="center left", bbox_to_anchor=(0.95, 0.5),
            frameon=False, fontsize=8.5, labelcolor=TEXT_PRIMARY
        )
        fig.tight_layout()
        self.final_dist_canvas = FigureCanvasTkAgg(fig, master=self.final_dist_container)
        self.final_dist_canvas.draw()
        self.final_dist_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        if self.final_imp_canvas:
            self.final_imp_canvas.get_tk_widget().destroy()

        feats = best["top_feats"][::-1]
        imps = best["top_imps"][::-1]
        max_imp = max(imps) if imps and max(imps) > 0 else 1.0

        fig2 = Figure(figsize=(5.4, 2.7), dpi=100, facecolor=CARD_INNER)
        ax2 = fig2.add_subplot(111)
        ax2.set_facecolor(CARD_INNER)

        bar_colors = [NEON_PURPLE_GLOW if i == len(imps)-1 else "#6366f1" if i >= len(imps)-3 else "#3b82f6" for i in range(len(imps))]
        bars = ax2.barh(feats, imps, color=bar_colors, height=0.65)
        for bar, val in zip(bars, imps):
            ax2.text(
                val + max_imp * 0.02, bar.get_y() + bar.get_height()/2,
                f"{val*100:.1f}%", va="center", ha="left",
                color=TEXT_PRIMARY, fontsize=7.5, fontweight="bold"
            )

        ax2.set_xlim(0, max_imp * 1.18)
        ax2.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=7.5)
        ax2.tick_params(axis="y", colors=TEXT_PRIMARY, labelsize=8)
        ax2.grid(axis="x", linestyle=":", color=BORDER_COLOR, alpha=0.6)
        for sp in ("top", "right", "bottom"):
            ax2.spines[sp].set_visible(False)
        ax2.spines["left"].set_color(BORDER_COLOR)
        fig2.tight_layout()
        self.final_imp_canvas = FigureCanvasTkAgg(fig2, master=self.final_imp_container)
        self.final_imp_canvas.draw()
        self.final_imp_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        self.final_lb_tree.delete(*self.final_lb_tree.get_children())
        for idx, r in enumerate(ranked, start=1):
            m = r["metrics"]
            badge = f"#{idx} ★" if idx == 1 else f"#{idx}"
            self.final_lb_tree.insert(
                "", "end",
                values=(badge, r["algo"], f"{m['macro_f1']:.2f}%", f"{m['accuracy']:.2f}%", f"{m['precision']:.2f}%", f"{m['recall']:.2f}%", f"{r['fpr']:.2f}%", f"{r['train_time']:.2f}s")
            )