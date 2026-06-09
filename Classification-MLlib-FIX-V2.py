# -*- coding: utf-8 -*-
"""
MLlib Classification Dashboard - Multi-Algorithm
Algoritma yang didukung:
- Decision Tree (PySpark MLlib)
- KNN (Scikit-learn)
- Naive Bayes (PySpark MLlib)

Fix utama:
- Spark tidak lagi membuat DataFrame dari pandas/list.
- Dataset disimpan ke CSV sementara lalu dibaca memakai spark.read.csv.
- Ini menghindari error Python worker exited unexpectedly saat training/evaluasi.

Jalankan:
    conda activate spark311
    cd /d D:\MLlib
    python Classification-MLlib-FIX-V2.py
"""

import os
import sys
import re
import tempfile
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["PYTHONPATH"] = ""

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import DecisionTreeClassifier, NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score as sklearn_f1_score, confusion_matrix as sklearn_confusion_matrix


APP_TITLE = "MLlib Classification Dashboard"
COPYRIGHT_TEXT = "© Sulis Sandiwarno 2026 - Modified By Kelompok 13"
ALGORITHMS = ["Decision Tree", "KNN", "Naive Bayes"]
TARGET_COLUMN = "risiko_akademik"

BG = "#f3f4f7"
CARD_BG = "#ffffff"
PRIMARY = "#0f4c81"
PRIMARY_DARK = "#0b3a63"
GREEN = "#16a34a"
RED = "#dc2626"
ORANGE = "#f97316"
PURPLE = "#7c3aed"


def normalize_col(col):
    col = str(col).strip().lower()
    col = re.sub(r"\s+", "_", col)
    col = re.sub(r"[^a-z0-9_]+", "_", col)
    col = re.sub(r"_+", "_", col).strip("_")
    return col


class App:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1360x830")
        self.root.minsize(1180, 720)
        self.root.configure(bg=BG)
        try:
            self.root.state("zoomed")
        except Exception:
            try:
                self.root.attributes("-zoomed", True)
            except Exception:
                pass

        self.file_path = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Siap. Upload dataset CSV/XLSX.")
        self.algorithm_var = tk.StringVar(value="Decision Tree")
        self.test_size = tk.StringVar(value="0.25")
        self.max_depth = tk.StringVar(value="5")
        self.min_leaf = tk.StringVar(value="2")
        self.random_state = tk.StringVar(value="42")
        self.k_neighbors = tk.StringVar(value="5")
        self.nb_smoothing = tk.StringVar(value="1.0")
        self.nb_model_type = tk.StringVar(value="multinomial")

        self.spark = None
        self.pdf = None
        self.spark_csv_path = None
        self.df = None
        self.model = None
        self.sklearn_model = None
        self.predictions = None
        self.pred_pdf = None
        self.label_map = {}
        self.feature_cols = []
        self.accuracy = None
        self.f1 = None
        self.current_algorithm = None

        self.setup_style()
        self.build_ui()
        self.build_menu()
        self.init_spark()

    def setup_style(self):
        style = ttk.Style()
        try:
            if "clam" in style.theme_names():
                style.theme_use("clam")
        except Exception:
            pass
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9), background="white", fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), background="#eaf4ff")
        style.configure("TNotebook.Tab", padding=(12, 7), font=("Segoe UI", 9, "bold"))

    def init_spark(self):
        try:
            self.spark = SparkSession.builder \
                .appName("MLlib Classification Dashboard") \
                .master("local[1]") \
                .config("spark.sql.shuffle.partitions", "1") \
                .config("spark.default.parallelism", "1") \
                .config("spark.python.worker.reuse", "false") \
                .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
                .getOrCreate()
            self.spark.sparkContext.setLogLevel("ERROR")
            self.log("SparkSession berhasil dibuat.")
        except Exception as e:
            messagebox.showerror("Spark Error", str(e))


    def build_menu(self):
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Upload Dataset CSV/XLSX", command=self.load_file)
        file_menu.add_command(label="Audit Dataset", command=self.audit_dataset)
        file_menu.add_separator()
        file_menu.add_command(label="Latih Model Klasifikasi", command=self.train_model)
        file_menu.add_command(label="Visual Dashboard", command=self.show_visual)
        file_menu.add_command(label="Prediksi Data Baru", command=self.predict_popup)
        file_menu.add_separator()
        file_menu.add_command(label="Output Tree Variabel", command=self.show_selected_variable_tree_output)
        file_menu.add_command(label="Tampilkan Bar Graph", command=self.process_target_bar_visual)
        file_menu.add_separator()
        file_menu.add_command(label="Reset", command=self.reset_app)
        file_menu.add_separator()
        file_menu.add_command(label="Keluar", command=self.on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        visual_menu = tk.Menu(menubar, tearoff=0)
        visual_menu.add_command(label="Visual Dashboard", command=self.show_visual)
        visual_menu.add_command(label="Bar Graph Target Class", command=self.process_target_bar_visual)
        visual_menu.add_command(label="Tree Diagram Variabel", command=self.show_selected_variable_tree_output)
        visual_menu.add_separator()
        visual_menu.add_command(label="Pilih Tab Visual Gallery", command=lambda: self.notebook.select(self.tab_visual))
        visual_menu.add_command(label="Pilih Tab Analisis Data", command=lambda: self.notebook.select(self.tab_analysis))
        menubar.add_cascade(label="Visualisasi", menu=visual_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(
            label="Tentang",
            command=lambda: messagebox.showinfo(
                "Tentang",
                f"{APP_TITLE}\n{COPYRIGHT_TEXT}\n\nMLlib Classification Dashboard\nAlgoritma: Decision Tree, KNN, Naive Bayes"
            )
        )
        menubar.add_cascade(label="Bantuan", menu=help_menu)

        self.root.config(menu=menubar)

    def build_ui(self):
        header = tk.Frame(self.root, bg=PRIMARY, height=105)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text=APP_TITLE, bg=PRIMARY, fg="white", font=("Segoe UI", 23, "bold")).pack(anchor="w", padx=24, pady=(16, 2))
        tk.Label(header, text="Upload dataset CSV/XLSX, pilih algoritma (Decision Tree / KNN / Naive Bayes), latih, evaluasi, dan prediksi.", bg=PRIMARY, fg="white", font=("Segoe UI", 10)).pack(anchor="w", padx=26)
        tk.Label(header, text=COPYRIGHT_TEXT, bg=PRIMARY, fg="white", font=("Segoe UI", 9, "bold")).place(relx=0.985, rely=0.42, anchor="e")
        tk.Label(header, text="(Muhamad Nur Arif, Muhammad Nurul Arsy, Rehan Saputra)", bg=PRIMARY, fg="#cbd5e1", font=("Segoe UI", 8, "italic")).place(relx=0.985, rely=0.68, anchor="e")

        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=12, pady=12)

        left_container = tk.Frame(main, bg=CARD_BG, width=350, highlightthickness=1, highlightbackground="#dbeafe")
        left_container.pack(side="left", fill="y", padx=(0, 10))
        left_container.pack_propagate(False)

        # Buat canvas dan scrollbar untuk panel kiri
        canvas = tk.Canvas(left_container, bg=CARD_BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=CARD_BG)

        # Bind agar scrollregion selalu update saat isi frame berubah
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        # Tambahkan frame ke dalam canvas (width - 15px untuk ruang scrollbar)
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw", width=335)
        canvas.configure(yscrollcommand=scrollbar.set)

        # Mouse wheel scrolling (hanya saat mouse di area canvas)
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
            
        def _bind_mousewheel(event):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)
            
        def _unbind_mousewheel(event):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _bind_mousewheel)
        canvas.bind("<Leave>", _unbind_mousewheel)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        right = tk.Frame(main, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        self.build_control(scrollable_frame)
        self.build_tabs(right)

        status = tk.Frame(self.root, bg="#eef6ff", height=34)
        status.pack(side="bottom", fill="x")
        status.pack_propagate(False)
        tk.Label(status, textvariable=self.status_var, bg="#eef6ff", fg=PRIMARY, anchor="w", font=("Segoe UI", 9, "bold")).pack(side="left", fill="x", expand=True, padx=12)
        tk.Label(status, text=datetime.now().strftime("%Y-%m-%d"), bg="#eef6ff", fg=PRIMARY_DARK, font=("Segoe UI", 9, "bold")).pack(side="right", padx=12)


    def build_control(self, parent):
        # Header Control Panel
        tk.Label(parent, text="Control Panel", bg=CARD_BG, fg="#111827", font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=18, pady=(18, 4))
        tk.Label(parent, text="Ikuti tahapan di bawah secara berurutan untuk melatih model klasifikasi.", bg=CARD_BG, fg="#64748b", wraplength=280, justify="left", font=("Segoe UI", 9)).pack(anchor="w", padx=18, pady=(0, 12))

        # --- Langkah 1: Persiapan Data ---
        step1 = tk.Frame(parent, bg="#f8fafc", highlightthickness=1, highlightbackground="#e2e8f0")
        step1.pack(fill="x", padx=14, pady=6)
        tk.Label(step1, text="Tahap 1: Persiapan Data", bg="#f8fafc", fg="#334155", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(10, 6))
        self.button(step1, "📂 Upload Dataset CSV/XLSX", self.load_file, PRIMARY)
        self.button(step1, "🔎 Audit Dataset", self.audit_dataset, PRIMARY_DARK)
        
        # Info Dataset singkat dipindah ke dalam Langkah 1
        tk.Label(step1, text="Kolom target: risiko_akademik\nMinimal fitur numerik (ipk, kehadiran, dll)", bg="#f8fafc", fg="#64748b", justify="left", font=("Segoe UI", 8)).pack(anchor="w", padx=12, pady=(4, 10))

        # --- Langkah 2: Konfigurasi & Model ---
        step2 = tk.Frame(parent, bg="#f0fdf4", highlightthickness=1, highlightbackground="#bbf7d0")
        step2.pack(fill="x", padx=14, pady=6)
        tk.Label(step2, text="Tahap 2: Pemodelan", bg="#f0fdf4", fg="#166534", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(10, 6))
        
        tk.Label(step2, text="Pilih Algoritma:", bg="#f0fdf4", fg="#166534", font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(0, 2))
        self.algo_combo = ttk.Combobox(step2, textvariable=self.algorithm_var, values=ALGORITHMS, state="readonly", width=22, font=("Segoe UI", 10))
        self.algo_combo.pack(fill="x", padx=12, pady=(0, 4))
        self.algo_indicator = tk.Label(step2, text="▶ Decision Tree (PySpark MLlib)", bg="#dcfce7", fg="#166534", font=("Segoe UI", 8, "bold"), padx=6, pady=2)
        self.algo_indicator.pack(fill="x", padx=12, pady=(0, 8))
        self.algo_combo.bind("<<ComboboxSelected>>", lambda e: self._on_algorithm_change())

        # Parameter frame menempel di Langkah 2
        self.param_frame = tk.Frame(step2, bg="#f0fdf4")
        self.param_frame.pack(fill="x", padx=4, pady=2)
        self._build_param_fields()

        # Tombol utama
        tk.Label(step2, text="", bg="#f0fdf4", font=("Segoe UI", 2)).pack() # Spacing
        self.button(step2, "🚀 Latih Model Klasifikasi", self.train_model, GREEN)
        tk.Label(step2, text="", bg="#f0fdf4", font=("Segoe UI", 4)).pack() # Spacing

        # --- Langkah 3: Analisis & Prediksi ---
        step3 = tk.Frame(parent, bg="#faf5ff", highlightthickness=1, highlightbackground="#e9d5ff")
        step3.pack(fill="x", padx=14, pady=6)
        tk.Label(step3, text="Tahap 3: Hasil & Prediksi", bg="#faf5ff", fg="#6b21a8", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(10, 6))
        
        self.button(step3, "📊 Buka Visual Dashboard", self.show_visual, PURPLE)
        self.button(step3, "🧪 Prediksi Data Baru", self.predict_popup, ORANGE)
        tk.Label(step3, text="", bg="#faf5ff", font=("Segoe UI", 4)).pack() # Spacing

        # --- Utilitas (Bawah) ---
        util_frame = tk.Frame(parent, bg=CARD_BG)
        util_frame.pack(fill="x", padx=14, pady=(16, 8))
        self.button(util_frame, "🧹 Reset Aplikasi", self.reset_app, RED)

    def _on_algorithm_change(self):
        algo = self.algorithm_var.get()
        indicators = {
            "Decision Tree": ("▶ Decision Tree (PySpark MLlib)", "#dcfce7"),
            "KNN": ("▶ KNN / K-Nearest Neighbors (Scikit-learn)", "#dcfce7"),
            "Naive Bayes": ("▶ Naive Bayes (PySpark MLlib)", "#dcfce7"),
        }
        text, bg = indicators.get(algo, ("▶ " + algo, "#dcfce7"))
        self.algo_indicator.configure(text=text, bg=bg)
        self._build_param_fields()

    def _build_param_fields(self):
        for w in self.param_frame.winfo_children():
            w.destroy()
        algo = self.algorithm_var.get()
        
        # Helper to maintain background color based on step2 color
        bg_col = "#f0fdf4" 

        if algo == "Decision Tree":
            self.param_row(self.param_frame, "Test size", self.test_size, bg_col)
            self.param_row(self.param_frame, "Max depth", self.max_depth, bg_col)
            self.param_row(self.param_frame, "Min leaf", self.min_leaf, bg_col)
            self.param_row(self.param_frame, "Random state", self.random_state, bg_col)
        elif algo == "KNN":
            self.param_row(self.param_frame, "Test size", self.test_size, bg_col)
            self.param_row(self.param_frame, "K (tetangga)", self.k_neighbors, bg_col)
            self.param_row(self.param_frame, "Random state", self.random_state, bg_col)
        elif algo == "Naive Bayes":
            self.param_row(self.param_frame, "Test size", self.test_size, bg_col)
            self.param_row(self.param_frame, "Smoothing", self.nb_smoothing, bg_col)
            nb_type_row = tk.Frame(self.param_frame, bg=bg_col)
            nb_type_row.pack(fill="x", padx=8, pady=2)
            tk.Label(nb_type_row, text="Model type", bg=bg_col, font=("Segoe UI", 9)).pack(side="left")
            ttk.Combobox(nb_type_row, textvariable=self.nb_model_type, values=["multinomial", "bernoulli", "gaussian"], state="readonly", width=12).pack(side="right")
            self.param_row(self.param_frame, "Random state", self.random_state, bg_col)

    def button(self, parent, text, command, color):
        tk.Button(parent, text=text, command=command, bg=color, fg="white", relief="flat", font=("Segoe UI", 9, "bold"), cursor="hand2", height=1).pack(fill="x", padx=12, pady=4)

    def param_row(self, parent, label, var, bg_col):
        row = tk.Frame(parent, bg=bg_col)
        row.pack(fill="x", padx=8, pady=2)
        tk.Label(row, text=label, bg=bg_col, font=("Segoe UI", 9)).pack(side="left")
        tk.Entry(row, textvariable=var, width=13).pack(side="right")

    def build_tabs(self, parent):
        card = tk.Frame(parent, bg=CARD_BG, highlightthickness=1, highlightbackground="#dbeafe")
        card.pack(fill="both", expand=True)
        self.notebook = ttk.Notebook(card)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=12)

        self.tab_data = ttk.Frame(self.notebook)
        self.tab_audit = ttk.Frame(self.notebook)
        self.tab_eval = ttk.Frame(self.notebook)
        self.tab_analysis = ttk.Frame(self.notebook)
        self.tab_visual = ttk.Frame(self.notebook)
        self.tab_rules = ttk.Frame(self.notebook)
        self.tab_log = ttk.Frame(self.notebook)

        for tab, name in [
            (self.tab_data, "Data"),
            (self.tab_audit, "Audit"),
            (self.tab_eval, "Evaluasi"),
            (self.tab_analysis, "Analisis Data"),
            (self.tab_visual, "Visual Gallery"),
            (self.tab_rules, "Model Info"),
            (self.tab_log, "Log")
        ]:
            self.notebook.add(tab, text=name)

        self.init_data_tab()
        self.init_text_tab(self.tab_audit, "Audit Dataset", "audit_text")
        self.init_text_tab(self.tab_eval, "Hasil Evaluasi", "eval_text")
        self.init_analysis_tab()
        self.init_visual_tab()
        self.init_text_tab(self.tab_rules, "Model Info / Rules", "rules_text")
        self.init_text_tab(self.tab_log, "Log Proses", "log_text")

    def init_data_tab(self):
        top = tk.Frame(self.tab_data)
        top.pack(fill="x", padx=10, pady=8)
        tk.Label(top, text="File:").pack(side="left")
        tk.Entry(top, textvariable=self.file_path).pack(side="left", fill="x", expand=True, padx=6)
        tk.Button(top, text="Browse", command=self.load_file, bg=PRIMARY, fg="white").pack(side="left")
        frame = tk.LabelFrame(self.tab_data, text="Preview Dataset")
        frame.pack(fill="both", expand=True, padx=10, pady=8)
        self.data_table = ttk.Treeview(frame, show="headings")
        y = ttk.Scrollbar(frame, orient="vertical", command=self.data_table.yview)
        x = ttk.Scrollbar(frame, orient="horizontal", command=self.data_table.xview)
        self.data_table.configure(yscrollcommand=y.set, xscrollcommand=x.set)
        self.data_table.grid(row=0, column=0, sticky="nsew")
        y.grid(row=0, column=1, sticky="ns")
        x.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

    def init_text_tab(self, tab, title, attr):
        frame = tk.LabelFrame(tab, text=title)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        text = tk.Text(frame, wrap="word", font=("Consolas", 10), bg="white")
        y = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=y.set)
        text.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        y.pack(side="right", fill="y", pady=8, padx=(0, 8))
        setattr(self, attr, text)



    def init_analysis_tab(self):
        outer = tk.LabelFrame(self.tab_analysis, text="Analisis Data Berbasis Target Class")
        outer.pack(fill="both", expand=True, padx=12, pady=12)

        header = tk.Frame(outer, bg="white")
        header.pack(fill="x", padx=12, pady=(10, 6))
        header.columnconfigure(0, weight=1)

        tk.Label(
            header,
            text="Target class tetap: risiko_akademik. Pilih jumlah variabel, lalu pilih variabel yang ingin divisualisasikan.",
            bg="white",
            fg="#111827",
            font=("Segoe UI", 13, "bold"),
            anchor="w"
        ).grid(row=0, column=0, sticky="w")

        tk.Button(
            header,
            text="Refresh Variabel",
            command=self.refresh_analysis_variables,
            bg=PRIMARY,
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            width=16
        ).grid(row=0, column=1, sticky="e")

        control = tk.Frame(outer, bg="#eef6ff", highlightthickness=1, highlightbackground="#cbd5e1")
        control.pack(fill="x", padx=12, pady=(4, 8))
        for i in range(6):
            control.columnconfigure(i, weight=1)

        self.analysis_num_var = tk.StringVar(value="2")
        tk.Label(control, text="Jumlah variabel:", bg="#eef6ff", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", padx=(12, 6), pady=10)
        self.analysis_num_combo = ttk.Combobox(control, textvariable=self.analysis_num_var, values=["1", "2", "3", "4", "5"], state="readonly", width=8)
        self.analysis_num_combo.grid(row=0, column=1, sticky="w", padx=6, pady=10)
        self.analysis_num_combo.bind("<<ComboboxSelected>>", lambda e: self.rebuild_variable_selectors())

        tk.Label(control, text="Target class:", bg="#eef6ff", font=("Segoe UI", 10, "bold")).grid(row=0, column=2, sticky="e", padx=(12, 6), pady=10)
        self.analysis_target_label = tk.Label(control, text=TARGET_COLUMN, bg="#dbeafe", fg=PRIMARY_DARK, font=("Segoe UI", 10, "bold"), padx=12, pady=4)
        self.analysis_target_label.grid(row=0, column=3, sticky="w", padx=6, pady=10)

        self.variable_selector_frame = tk.Frame(control, bg="#eef6ff")
        self.variable_selector_frame.grid(row=1, column=0, columnspan=6, sticky="ew", padx=12, pady=(0, 8))
        for i in range(5):
            self.variable_selector_frame.columnconfigure(i, weight=1)

        self.analysis_var_list = []
        self.rebuild_variable_selectors()

        tk.Button(
            control,
            text="📊 Tampilkan Bar Graph",
            command=self.process_target_bar_visual,
            bg=PRIMARY_DARK,
            fg="white",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            height=1
        ).grid(row=2, column=0, columnspan=3, sticky="ew", padx=12, pady=(4, 12))

        tk.Button(
            control,
            text="🌳 Output Tree Variabel",
            command=self.show_selected_variable_tree_output,
            bg="#16a34a",
            fg="white",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            height=1
        ).grid(row=2, column=3, columnspan=3, sticky="ew", padx=12, pady=(4, 12))

        hint = (
            "Visualisasi dibuat dalam bentuk bar graph saja. "
            "Setiap variabel yang dipilih dibandingkan terhadap target class risiko_akademik. "
            "Tombol Output Tree Variabel menampilkan ringkasan keputusan Decision Tree berdasarkan variabel yang dipilih."
        )
        tk.Label(control, text=hint, bg="#eef6ff", fg="#475569", wraplength=950, justify="left", font=("Segoe UI", 9)).grid(row=3, column=0, columnspan=6, sticky="ew", padx=12, pady=(0, 10))

        frame = tk.LabelFrame(outer, text="Output Analisis Terakhir")
        frame.pack(fill="both", expand=True, padx=12, pady=8)
        self.analysis_decision_text = tk.Text(frame, wrap="word", font=("Segoe UI", 11), bg="#f8fafc", fg="#111827", padx=14, pady=12)
        y = ttk.Scrollbar(frame, orient="vertical", command=self.analysis_decision_text.yview)
        self.analysis_decision_text.configure(yscrollcommand=y.set)
        self.analysis_decision_text.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        y.pack(side="right", fill="y", pady=8, padx=(0, 8))
        self.analysis_decision_text.insert("1.0", "Upload dataset terlebih dahulu, pilih jumlah variabel, lalu tampilkan bar graph.")
        self.analysis_decision_text.configure(state="disabled")

    def rebuild_variable_selectors(self):
        if hasattr(self, "variable_selector_frame"):
            for w in self.variable_selector_frame.winfo_children():
                w.destroy()

        self.analysis_var_list = []
        try:
            n = int(self.analysis_num_var.get())
        except Exception:
            n = 2

        values = self._available_analysis_columns()
        defaults = ["ipk", "kehadiran", "jam_belajar", "tugas_selesai", "motivasi"]
        defaults = [d for d in defaults if d in values]
        if len(defaults) < n:
            defaults += [v for v in values if v not in defaults]

        for i in range(n):
            box = tk.Frame(self.variable_selector_frame, bg="#eef6ff")
            box.grid(row=0, column=i, sticky="ew", padx=5, pady=4)
            tk.Label(box, text=f"Variabel {i+1}", bg="#eef6ff", font=("Segoe UI", 9, "bold")).pack(anchor="w")
            var = tk.StringVar(value=defaults[i] if i < len(defaults) else (values[0] if values else ""))
            combo = ttk.Combobox(box, textvariable=var, values=values, state="readonly", width=18)
            combo.pack(fill="x", pady=(3, 0))
            self.analysis_var_list.append((var, combo))

    def _available_analysis_columns(self):
        if self.pdf is None:
            return []
        exclude = {"id", "id_mahasiswa", "npm", "nim", "nama", "name", "no", "nomor", TARGET_COLUMN}
        cols = []
        for c in self.pdf.columns:
            if normalize_col(c) in exclude:
                continue
            s = pd.to_numeric(self.pdf[c], errors="coerce")
            if s.notna().mean() >= 0.70:
                cols.append(c)
        return cols

    def refresh_analysis_variables(self):
        values = self._available_analysis_columns()
        if hasattr(self, "analysis_var_list"):
            for var, combo in self.analysis_var_list:
                combo["values"] = values
                if values and var.get() not in values:
                    var.set(values[0])

    def _selected_analysis_variables(self):
        self.refresh_analysis_variables()
        selected = []
        for var, combo in getattr(self, "analysis_var_list", []):
            value = combo.get().strip() or var.get().strip()
            if value and value not in selected:
                selected.append(value)
        return selected

    def _set_analysis_output(self, text):
        if hasattr(self, "analysis_decision_text"):
            self.analysis_decision_text.configure(state="normal")
            self.analysis_decision_text.delete("1.0", "end")
            self.analysis_decision_text.insert("1.0", text)
            self.analysis_decision_text.configure(state="disabled")

    def process_target_bar_visual(self):
        if self.pdf is None:
            messagebox.showwarning("Data kosong", "Upload dataset terlebih dahulu.")
            return
        if TARGET_COLUMN not in self.pdf.columns:
            messagebox.showerror("Target tidak ada", f"Kolom target {TARGET_COLUMN} tidak ditemukan.")
            return

        selected = self._selected_analysis_variables()
        if not selected:
            messagebox.showwarning("Variabel kosong", "Pilih minimal 1 variabel.")
            return

        text = self._target_bar_summary(selected)
        self._set_analysis_output(text)
        self.show_target_bar_popup(selected, text)

    def _target_bar_summary(self, selected):
        lines = []
        lines.append("OUTPUT VISUAL BAR GRAPH BERDASARKAN TARGET CLASS")
        lines.append("=" * 76)
        lines.append(f"Target class     : {TARGET_COLUMN}")
        lines.append(f"Jumlah variabel  : {len(selected)}")
        lines.append(f"Variabel dipilih : {', '.join(selected)}")
        lines.append(f"Jumlah data      : {len(self.pdf)} baris")
        lines.append("")
        lines.append("Ringkasan rata-rata variabel terhadap class:")
        lines.append("-" * 76)

        for col in selected:
            temp = self.pdf[[TARGET_COLUMN, col]].copy()
            temp[col] = pd.to_numeric(temp[col], errors="coerce")
            stats = temp.groupby(TARGET_COLUMN)[col].agg(["count", "mean", "median", "min", "max"]).sort_values("mean", ascending=False)
            lines.append("")
            lines.append(f"[{col}]")
            lines.append(stats.round(3).to_string())
            if len(stats) > 0:
                lines.append(f"Class dengan rata-rata {col} tertinggi: {stats.index[0]}")
        lines.append("")
        lines.append("Keputusan visual:")
        lines.append("Bar graph menunjukkan perbandingan rata-rata setiap variabel terhadap class risiko_akademik.")
        lines.append("Class dengan bar tertinggi memiliki nilai rata-rata terbesar untuk variabel tersebut.")
        return "\n".join(lines)

    def show_target_bar_popup(self, selected, summary_text):
        popup = tk.Toplevel(self.root)
        popup.title("Visual Bar Graph Target Class risiko_akademik")
        sw, sh = popup.winfo_screenwidth(), popup.winfo_screenheight()
        w = min(1320, max(1120, sw - 80))
        h = min(840, max(720, sh - 90))
        popup.geometry(f"{w}x{h}+30+20")
        try:
            popup.state("zoomed")
        except Exception:
            try:
                popup.attributes("-zoomed", True)
            except Exception:
                pass
        popup.configure(bg=BG)
        popup.transient(self.root)

        header = tk.Frame(popup, bg=PRIMARY, height=88)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="Stacked Bar Graph Berdasarkan Target Class", bg=PRIMARY, fg="white", font=("Segoe UI", 20, "bold")).pack(anchor="w", padx=24, pady=(14, 0))
        tk.Label(header, text=f"Target: {TARGET_COLUMN} | Variabel: {', '.join(selected)}", bg=PRIMARY, fg="white", font=("Segoe UI", 9)).pack(anchor="w", padx=26, pady=(2, 0))

        action = tk.Frame(popup, bg="#eaf4ff", height=42)
        action.pack(fill="x")
        action.pack_propagate(False)
        tk.Label(action, text="Stacked bar membandingkan beberapa variabel terhadap class risiko_akademik dalam satu grafik.", bg="#eaf4ff", fg=PRIMARY, font=("Segoe UI", 9, "bold")).pack(side="left", padx=16)

        body = tk.Frame(popup, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=10)

        chart_card = tk.LabelFrame(body, text="Visualisasi Stacked Bar")
        chart_card.pack(fill="both", expand=True, padx=0, pady=(0, 8))

        fig = Figure(figsize=(12.4, 5.8), dpi=100)
        self._draw_target_bar_figure(fig, selected)
        canvas = FigureCanvasTkAgg(fig, chart_card)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=8)
        canvas.draw()

        note_card = tk.LabelFrame(body, text="Ringkasan Visual")
        note_card.pack(fill="x")
        note_card.configure(height=150)
        note_card.pack_propagate(False)

        note = tk.Text(note_card, wrap="word", font=("Segoe UI", 10), bg="#f8fafc", fg="#111827", padx=14, pady=10)
        sy = ttk.Scrollbar(note_card, orient="vertical", command=note.yview)
        note.configure(yscrollcommand=sy.set)
        note.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=8)
        sy.pack(side="right", fill="y", padx=(0, 10), pady=8)
        note.insert("1.0", summary_text)
        note.configure(state="disabled")

        def save_png():
            path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")], initialfile="stacked_bar_target_risiko_akademik.png")
            if path:
                fig.savefig(path, dpi=160, bbox_inches="tight")
                messagebox.showinfo("Simpan PNG", f"Visual berhasil disimpan:\n{path}")

        tk.Button(action, text="💾 Simpan PNG", command=save_png, bg="#16a34a", fg="white", relief="flat", font=("Segoe UI", 9, "bold"), width=16).pack(side="right", padx=(8, 14), pady=7)
        tk.Button(action, text="Tutup", command=popup.destroy, bg="#ef4444", fg="white", relief="flat", font=("Segoe UI", 9, "bold"), width=12).pack(side="right", padx=(8, 0), pady=7)

    def _draw_target_bar_figure(self, fig, selected):
        fig.clear()
        selected = [c for c in selected if c in self.pdf.columns]
        if not selected:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Tidak ada variabel dipilih", ha="center", va="center")
            return

        # STACKED BAR: satu grafik saja agar tidak bertumpuk saat variabel banyak.
        # Bar = target class risiko_akademik
        # Stack = variabel yang dipilih
        class_order = list(self.pdf[TARGET_COLUMN].astype(str).value_counts().index)
        means = []
        for col in selected:
            temp = self.pdf[[TARGET_COLUMN, col]].copy()
            temp[col] = pd.to_numeric(temp[col], errors="coerce")
            s = temp.groupby(TARGET_COLUMN)[col].mean().reindex(class_order)
            means.append(s)

        mean_df = pd.concat(means, axis=1)
        mean_df.columns = selected

        # Normalisasi 0-1 supaya variabel skala kecil seperti IPK tidak hilang
        # ketika digabung dengan variabel skala besar seperti kehadiran.
        plot_df = mean_df.copy()
        for col in plot_df.columns:
            mn = plot_df[col].min()
            mx = plot_df[col].max()
            if pd.isna(mn) or pd.isna(mx) or mx == mn:
                plot_df[col] = 0.0
            else:
                plot_df[col] = (plot_df[col] - mn) / (mx - mn)

        ax = fig.add_subplot(111)
        x = np.arange(len(plot_df.index))
        bottom = np.zeros(len(plot_df.index))

        for col in plot_df.columns:
            vals = plot_df[col].fillna(0).values
            bars = ax.bar(x, vals, bottom=bottom, label=col)
            for i, b in enumerate(bars):
                raw_val = mean_df[col].iloc[i]
                if vals[i] > 0.07:
                    ax.text(
                        b.get_x() + b.get_width()/2,
                        bottom[i] + vals[i]/2,
                        f"{col}\n{raw_val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold"
                    )
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(plot_df.index.astype(str), fontsize=10)
        ax.set_title("Stacked Bar Variabel terhadap Target risiko_akademik", fontsize=14, fontweight="bold")
        ax.set_xlabel("Target Class: risiko_akademik", fontsize=11)
        ax.set_ylabel("Skor kontribusi ternormalisasi", fontsize=11)
        ax.legend(title="Variabel", loc="upper right", fontsize=9)
        ax.grid(axis="y", alpha=0.25)

        note = (
            "Catatan: tinggi stack dinormalisasi 0-1 agar variabel berbeda skala "
            "tetap terbaca dalam satu grafik. Angka di dalam stack adalah rata-rata asli."
        )
        ax.text(0.01, -0.18, note, transform=ax.transAxes, fontsize=9, color="#475569", va="top")
        fig.subplots_adjust(left=0.08, right=0.96, top=0.86, bottom=0.23)

    def show_selected_variable_tree_output(self):
        if self.pdf is None:
            messagebox.showwarning("Data kosong", "Upload dataset terlebih dahulu.")
            return
        selected = self._selected_analysis_variables()
        if not selected:
            messagebox.showwarning("Variabel kosong", "Pilih minimal 1 variabel.")
            return

        text = self._selected_tree_output_text(selected)
        self._set_analysis_output(text)
        self.show_tree_diagram_popup(selected, text)

    def _selected_tree_output_text(self, selected):
        lines = []
        lines.append("OUTPUT TREE VARIABEL TERPILIH")
        lines.append("=" * 76)
        lines.append(f"Target class     : {TARGET_COLUMN}")
        lines.append(f"Variabel dipilih : {', '.join(selected)}")
        lines.append("")
        lines.append("Pohon keputusan ringkas berdasarkan rata-rata class:")
        lines.append("-" * 76)

        for col in selected:
            temp = self.pdf[[TARGET_COLUMN, col]].copy()
            temp[col] = pd.to_numeric(temp[col], errors="coerce")
            stats = temp.groupby(TARGET_COLUMN)[col].mean().sort_values(ascending=False)
            if len(stats) == 0:
                continue
            overall = temp[col].mean()
            lines.append("")
            lines.append(f"IF variabel = {col}")
            lines.append(f"   Threshold rata-rata dataset = {overall:.3f}")
            for cls, val in stats.items():
                arah = "TINGGI" if val >= overall else "RENDAH"
                lines.append(f"   - Class {cls}: rata-rata {val:.3f} → kategori {arah}")
            lines.append(f"THEN class paling dominan pada {col}: {stats.index[0]}")
        lines.append("")
        lines.append("Catatan:")
        lines.append("Output ini adalah interpretasi tree berbasis variabel yang dipilih pada menu Analisis Data.")
        lines.append("Model Decision Tree MLlib penuh tetap tersedia pada tab Tree Rules setelah tombol Latih Decision Tree MLlib dijalankan.")
        return "\n".join(lines)

    def show_tree_output_popup(self, selected, text):
        popup = tk.Toplevel(self.root)
        popup.title("Output Tree Variabel Terpilih")
        popup.geometry("950x700+80+40")
        popup.configure(bg=BG)
        popup.transient(self.root)

        tk.Label(popup, text="Output Tree Variabel Terpilih", bg=PRIMARY, fg="white", font=("Segoe UI", 18, "bold"), anchor="w", padx=18, pady=14).pack(fill="x")
        tk.Label(popup, text=f"Target: {TARGET_COLUMN} | Variabel: {', '.join(selected)}", bg="#eaf4ff", fg=PRIMARY, font=("Segoe UI", 10, "bold"), anchor="w", padx=18, pady=8).pack(fill="x")

        frame = tk.Frame(popup, bg="white")
        frame.pack(fill="both", expand=True, padx=14, pady=14)
        txt = tk.Text(frame, wrap="word", font=("Consolas", 11), bg="#f8fafc", fg="#111827", padx=14, pady=14)
        sy = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sy.set)
        txt.pack(side="left", fill="both", expand=True)
        sy.pack(side="right", fill="y")
        txt.insert("1.0", text)
        txt.configure(state="disabled")

    def show_tree_diagram_popup(self, selected, text):
        popup = tk.Toplevel(self.root)
        popup.title("Visual Tree Diagram Variabel Terpilih")
        sw, sh = popup.winfo_screenwidth(), popup.winfo_screenheight()
        w = min(1320, max(1120, sw - 80))
        h = min(840, max(720, sh - 90))
        popup.geometry(f"{w}x{h}+30+20")
        try:
            popup.state("zoomed")
        except Exception:
            try:
                popup.attributes("-zoomed", True)
            except Exception:
                pass
        popup.configure(bg=BG)
        popup.transient(self.root)

        header = tk.Frame(popup, bg=PRIMARY, height=88)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header,
            text="Visual Tree Diagram Variabel Terpilih",
            bg=PRIMARY,
            fg="white",
            font=("Segoe UI", 20, "bold")
        ).pack(anchor="w", padx=24, pady=(14, 0))
        tk.Label(
            header,
            text=f"Target: {TARGET_COLUMN} | Variabel: {', '.join(selected)}",
            bg=PRIMARY,
            fg="white",
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=26, pady=(2, 0))

        action = tk.Frame(popup, bg="#eaf4ff", height=42)
        action.pack(fill="x")
        action.pack_propagate(False)
        tk.Label(
            action,
            text="Diagram pohon menunjukkan hubungan variabel terpilih dengan class risiko_akademik.",
            bg="#eaf4ff",
            fg=PRIMARY,
            font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=16)

        body = tk.Frame(popup, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=10)

        chart_card = tk.LabelFrame(body, text="Tree Diagram")
        chart_card.pack(fill="both", expand=True, padx=0, pady=(0, 8))

        fig = Figure(figsize=(12.4, 5.9), dpi=100)
        self._draw_tree_diagram_figure(fig, selected)

        canvas = FigureCanvasTkAgg(fig, chart_card)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=8)
        canvas.draw()

        note_card = tk.LabelFrame(body, text="Penjelasan Tree")
        note_card.pack(fill="x")
        note_card.configure(height=150)
        note_card.pack_propagate(False)

        note = tk.Text(note_card, wrap="word", font=("Segoe UI", 10), bg="#f8fafc", fg="#111827", padx=14, pady=10)
        sy = ttk.Scrollbar(note_card, orient="vertical", command=note.yview)
        note.configure(yscrollcommand=sy.set)
        note.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=8)
        sy.pack(side="right", fill="y", padx=(0, 10), pady=8)
        note.insert("1.0", text)
        note.configure(state="disabled")

        def save_png():
            path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG", "*.png")],
                initialfile="tree_diagram_variabel_terpilih.png"
            )
            if path:
                fig.savefig(path, dpi=160, bbox_inches="tight")
                messagebox.showinfo("Simpan PNG", f"Tree diagram berhasil disimpan:\n{path}")

        tk.Button(action, text="💾 Simpan PNG", command=save_png, bg="#16a34a", fg="white", relief="flat", font=("Segoe UI", 9, "bold"), width=16).pack(side="right", padx=(8, 14), pady=7)
        tk.Button(action, text="Tutup", command=popup.destroy, bg="#ef4444", fg="white", relief="flat", font=("Segoe UI", 9, "bold"), width=12).pack(side="right", padx=(8, 0), pady=7)

    def _draw_tree_diagram_figure(self, fig, selected):
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        def node(x, y, label, width=0.18, height=0.075, fc="#eaf4ff", ec="#0f4c81", fontsize=9, weight="bold"):
            rect = matplotlib.patches.FancyBboxPatch(
                (x - width/2, y - height/2),
                width,
                height,
                boxstyle="round,pad=0.015,rounding_size=0.012",
                linewidth=1.4,
                edgecolor=ec,
                facecolor=fc
            )
            ax.add_patch(rect)
            ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, fontweight=weight, wrap=True)
            return rect

        def line(x1, y1, x2, y2, label=None):
            ax.annotate(
                "",
                xy=(x2, y2 + 0.04),
                xytext=(x1, y1 - 0.04),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#334155")
            )
            if label:
                ax.text((x1+x2)/2, (y1+y2)/2, label, ha="center", va="center", fontsize=8, color="#334155",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#cbd5e1"))

        root_x, root_y = 0.5, 0.91
        node(root_x, root_y, f"TARGET\n{TARGET_COLUMN}", width=0.24, height=0.09, fc="#dbeafe", fontsize=10)

        n = max(1, len(selected))
        xs = np.linspace(0.10, 0.90, n)
        var_y = 0.70
        class_y = 0.48
        leaf_y = 0.29

        for i, col in enumerate(selected):
            x = xs[i]
            line(root_x, root_y, x, var_y)
            node(x, var_y, f"Variabel\n{col}", width=0.18, height=0.08, fc="#f0fdf4", ec="#16a34a", fontsize=9)

            temp = self.pdf[[TARGET_COLUMN, col]].copy()
            temp[col] = pd.to_numeric(temp[col], errors="coerce")
            stats = temp.groupby(TARGET_COLUMN)[col].mean().sort_values(ascending=False)

            if len(stats) == 0:
                continue

            top_cls = str(stats.index[0])
            top_val = float(stats.iloc[0])
            low_cls = str(stats.index[-1])
            low_val = float(stats.iloc[-1])

            # Two class summary leaves per variable: highest and lowest branch.
            offset = 0.055 if n >= 4 else 0.075
            x_left = max(0.04, x - offset)
            x_right = min(0.96, x + offset)

            line(x, var_y, x_left, class_y, "tertinggi")
            node(x_left, class_y, f"{top_cls}\nmean={top_val:.2f}", width=0.14, height=0.075, fc="#fff7ed", ec="#f97316", fontsize=8)

            line(x, var_y, x_right, class_y, "terendah")
            node(x_right, class_y, f"{low_cls}\nmean={low_val:.2f}", width=0.14, height=0.075, fc="#fee2e2", ec="#dc2626", fontsize=8)

            line(x_left, class_y, x, leaf_y)
            node(x, leaf_y, f"Decision\n{col} → {top_cls}", width=0.16, height=0.075, fc="#f8fafc", ec="#64748b", fontsize=8)

        ax.text(
            0.5,
            0.08,
            "Tree diagram dibuat dari variabel terpilih terhadap target class risiko_akademik.\n"
            "Setiap cabang menunjukkan class dengan rata-rata tertinggi dan terendah untuk variabel tersebut.",
            ha="center",
            va="center",
            fontsize=10,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f8fafc", ec="#cbd5e1")
        )

        fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)


    def init_visual_tab(self):
        self.visual_frame = tk.Frame(self.tab_visual, bg="white")
        self.visual_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.show_visual()

    def set_text(self, widget, text):
        widget.delete("1.0", "end")
        widget.insert("1.0", text)

    def detect_target(self, cols):
        normalized = {normalize_col(c): c for c in cols}
        candidates = ["risiko_akademik", "risiko", "target", "class", "kelas", "label"]
        for c in candidates:
            if c in normalized:
                return normalized[c]
        return None

    def load_file(self):
        path = filedialog.askopenfilename(title="Pilih Dataset", filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx *.xls"), ("All", "*.*")])
        if not path:
            return
        try:
            self.file_path.set(path)
            if path.lower().endswith(".csv"):
                pdf = pd.read_csv(path)
            else:
                pdf = pd.read_excel(path)

            target_original = self.detect_target(pdf.columns)
            if target_original is None:
                messagebox.showerror("Upload Error", "Kolom target tidak ditemukan.\nGunakan salah satu: risiko_akademik, Risiko Akademik, target, class, label.")
                return

            pdf.columns = [normalize_col(c) for c in pdf.columns]
            if normalize_col(target_original) != TARGET_COLUMN:
                pdf = pdf.rename(columns={normalize_col(target_original): TARGET_COLUMN})

            pdf = pdf.dropna(how="all").dropna(axis=1, how="all")
            pdf[TARGET_COLUMN] = pdf[TARGET_COLUMN].astype(str).str.strip()

            for col in pdf.columns:
                if col != TARGET_COLUMN and col.lower() not in ["id", "id_mahasiswa", "nama", "name"]:
                    pdf[col] = pd.to_numeric(pdf[col], errors="coerce")

            self.feature_cols = [c for c in pdf.columns if c != TARGET_COLUMN and pd.api.types.is_numeric_dtype(pdf[c])]
            if not self.feature_cols:
                messagebox.showerror("Upload Error", "Tidak ada fitur numerik.")
                return

            pdf = pdf.dropna(subset=[TARGET_COLUMN])
            pdf[self.feature_cols] = pdf[self.feature_cols].fillna(pdf[self.feature_cols].mean(numeric_only=True))

            self.pdf = pdf

            # CRITICAL FIX: save pandas to temp CSV, then Spark reads it from JVM datasource.
            tmp_dir = tempfile.gettempdir()
            self.spark_csv_path = os.path.join(tmp_dir, "mllib_dashboard_upload_final.csv")
            self.pdf.to_csv(self.spark_csv_path, index=False)

            self.df = self.spark.read.csv(self.spark_csv_path, header=True, inferSchema=True)
            self.refresh_table()
            self.refresh_analysis_variables()
            self.audit_dataset(show_popup=False)
            self.status_var.set("Dataset berhasil di-upload.")
            self.log(f"Dataset upload: {path}")
            self.notebook.select(self.tab_data)

        except Exception as e:
            messagebox.showerror("Upload Error", str(e))
            self.log(traceback.format_exc())

    def refresh_table(self):
        self.data_table.delete(*self.data_table.get_children())
        cols = list(self.pdf.columns)
        self.data_table["columns"] = cols
        for col in cols:
            self.data_table.heading(col, text=col)
            self.data_table.column(col, width=130, anchor="center")
        for _, row in self.pdf.head(150).iterrows():
            self.data_table.insert("", "end", values=list(row))

    def audit_dataset(self, show_popup=True):
        if self.pdf is None:
            if show_popup:
                messagebox.showwarning("Data kosong", "Upload dataset terlebih dahulu.")
            return

        class_counts = self.pdf[TARGET_COLUMN].value_counts()
        text = []
        text.append("AUDIT DATASET")
        text.append("=" * 70)
        text.append(f"Jumlah baris        : {len(self.pdf)}")
        text.append(f"Jumlah kolom        : {len(self.pdf.columns)}")
        text.append(f"Kolom target        : {TARGET_COLUMN}")
        text.append(f"Fitur numerik       : {', '.join(self.feature_cols)}")
        text.append("")
        text.append("DISTRIBUSI CLASS")
        text.append("-" * 70)
        for k, v in class_counts.items():
            text.append(f"- {k}: {v}")
        text.append("")
        text.append("KOLOM DATASET")
        text.append("-" * 70)
        for c in self.pdf.columns:
            text.append(f"- {c} | dtype={self.pdf[c].dtype} | missing={self.pdf[c].isna().sum()}")

        self.set_text(self.audit_text, "\n".join(text))
        self.status_var.set("Audit selesai.")
        self.log("Audit selesai.")
        self.notebook.select(self.tab_audit)

    def train_model(self):
        if self.pdf is None or self.df is None:
            messagebox.showwarning("Data kosong", "Upload dataset terlebih dahulu.")
            return

        algo = self.algorithm_var.get()
        self.current_algorithm = algo

        try:
            if algo == "Decision Tree":
                self._train_decision_tree()
            elif algo == "KNN":
                self._train_knn()
            elif algo == "Naive Bayes":
                self._train_naive_bayes()
            else:
                messagebox.showerror("Error", f"Algoritma tidak dikenal: {algo}")
                return

            self.show_visual()
            self.status_var.set(f"[{algo}] Training selesai. Accuracy={self.accuracy:.3f}, F1={self.f1:.3f}")
            self.log(f"[{algo}] Training sukses. Accuracy={self.accuracy:.4f}, F1={self.f1:.4f}")
            self.notebook.select(self.tab_eval)

        except Exception as e:
            messagebox.showerror("Training Error", str(e))
            self.log(traceback.format_exc())

    def _train_decision_tree(self):
        test_size = float(self.test_size.get())
        max_depth = int(float(self.max_depth.get()))
        min_leaf = int(float(self.min_leaf.get()))
        seed = int(float(self.random_state.get()))

        indexer = StringIndexer(inputCol=TARGET_COLUMN, outputCol="label", handleInvalid="skip")
        indexer_model = indexer.fit(self.df)
        indexed = indexer_model.transform(self.df)
        self.label_map = {i: label for i, label in enumerate(indexer_model.labels)}

        assembler = VectorAssembler(inputCols=self.feature_cols, outputCol="features", handleInvalid="skip")
        dataset = assembler.transform(indexed).select("features", "label", TARGET_COLUMN)

        train, test = dataset.randomSplit([1 - test_size, test_size], seed=seed)

        clf = DecisionTreeClassifier(
            labelCol="label",
            featuresCol="features",
            maxDepth=max_depth,
            minInstancesPerNode=min_leaf,
            seed=seed
        )

        self.model = clf.fit(train)
        self.sklearn_model = None
        self.predictions = self.model.transform(test)

        evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
        evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

        self.accuracy = evaluator_acc.evaluate(self.predictions)
        self.f1 = evaluator_f1.evaluate(self.predictions)

        rows = self.predictions.select(TARGET_COLUMN, "label", "prediction").collect()
        self.pred_pdf = pd.DataFrame([r.asDict() for r in rows])

        cm = pd.crosstab(self.pred_pdf["label"], self.pred_pdf["prediction"], rownames=["Actual"], colnames=["Predicted"], dropna=False)

        text = []
        text.append("HASIL EVALUASI DECISION TREE (PySpark MLlib)")
        text.append("=" * 70)
        text.append(f"Algoritma   : Decision Tree")
        text.append(f"Framework   : PySpark MLlib")
        text.append(f"Jumlah data : {len(self.pdf)}")
        text.append(f"Test size   : {test_size}")
        text.append(f"Max depth   : {max_depth}")
        text.append(f"Min leaf    : {min_leaf}")
        text.append(f"Accuracy    : {self.accuracy:.4f}")
        text.append(f"F1 Score    : {self.f1:.4f}")
        text.append("")
        text.append("LABEL MAP")
        text.append("-" * 70)
        for idx, label in self.label_map.items():
            text.append(f"{idx} = {label}")
        text.append("")
        text.append("CONFUSION MATRIX")
        text.append("-" * 70)
        text.append(cm.to_string())
        text.append("")
        text.append("INTERPRETASI")
        text.append("-" * 70)
        text.append("Decision Tree MLlib berhasil dilatih dari dataset upload.")
        text.append("Model mengklasifikasikan target risiko_akademik berdasarkan fitur numerik.")

        self.set_text(self.eval_text, "\n".join(text))

        rules = []
        rules.append("DECISION TREE RULES")
        rules.append("=" * 70)
        rules.append("Feature index mapping:")
        for i, c in enumerate(self.feature_cols):
            rules.append(f"feature {i} = {c}")
        rules.append("")
        rules.append(str(self.model.toDebugString))
        self.set_text(self.rules_text, "\n".join(rules))

    def _train_knn(self):
        test_size = float(self.test_size.get())
        k = int(float(self.k_neighbors.get()))
        seed = int(float(self.random_state.get()))

        # Encode target labels
        le = LabelEncoder()
        y = le.fit_transform(self.pdf[TARGET_COLUMN].astype(str))
        self.label_map = {i: label for i, label in enumerate(le.classes_)}
        X = self.pdf[self.feature_cols].values

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)

        self.sklearn_model = knn
        self.model = None  # No PySpark model
        self.predictions = None  # No PySpark predictions

        self.accuracy = accuracy_score(y_test, y_pred)
        self.f1 = sklearn_f1_score(y_test, y_pred, average="weighted")

        self.pred_pdf = pd.DataFrame({
            "label": y_test,
            "prediction": y_pred,
            TARGET_COLUMN: [le.inverse_transform([yt])[0] for yt in y_test]
        })

        cm = pd.crosstab(
            pd.Series(y_test, name="Actual"),
            pd.Series(y_pred, name="Predicted"),
            dropna=False
        )

        text = []
        text.append("HASIL EVALUASI KNN (Scikit-learn)")
        text.append("=" * 70)
        text.append(f"Algoritma   : K-Nearest Neighbors (KNN)")
        text.append(f"Framework   : Scikit-learn")
        text.append(f"Jumlah data : {len(self.pdf)}")
        text.append(f"Test size   : {test_size}")
        text.append(f"K (tetangga): {k}")
        text.append(f"Accuracy    : {self.accuracy:.4f}")
        text.append(f"F1 Score    : {self.f1:.4f}")
        text.append("")
        text.append("LABEL MAP")
        text.append("-" * 70)
        for idx, label in self.label_map.items():
            text.append(f"{idx} = {label}")
        text.append("")
        text.append("CONFUSION MATRIX")
        text.append("-" * 70)
        text.append(cm.to_string())
        text.append("")
        text.append("INTERPRETASI")
        text.append("-" * 70)
        text.append("KNN mengklasifikasikan data berdasarkan jarak terhadap K tetangga terdekat.")
        text.append("Model ini tidak membangun 'aturan' eksplisit seperti Decision Tree,")
        text.append("melainkan mengandalkan kedekatan data dalam ruang fitur.")

        self.set_text(self.eval_text, "\n".join(text))

        # Model Info for KNN
        rules = []
        rules.append("KNN MODEL INFO")
        rules.append("=" * 70)
        rules.append(f"K (tetangga)     : {k}")
        rules.append(f"Metric           : minkowski (default, p=2 → Euclidean)")
        rules.append(f"Jumlah fitur     : {len(self.feature_cols)}")
        rules.append(f"Fitur            : {', '.join(self.feature_cols)}")
        rules.append(f"Training samples : {len(X_train)}")
        rules.append(f"Test samples     : {len(X_test)}")
        rules.append("")
        rules.append("CATATAN")
        rules.append("-" * 70)
        rules.append("KNN adalah algoritma lazy learning — tidak membangun model eksplisit.")
        rules.append("Prediksi dilakukan dengan mencari K data training terdekat")
        rules.append("dan melakukan voting mayoritas dari label kelas mereka.")
        rules.append("")
        rules.append("FITUR RATA-RATA PER CLASS (dari training data)")
        rules.append("-" * 70)
        train_pdf = pd.DataFrame(X_train, columns=self.feature_cols)
        train_pdf["class"] = [self.label_map.get(yt, str(yt)) for yt in y_train]
        rules.append(train_pdf.groupby("class")[self.feature_cols].mean().round(3).to_string())
        self.set_text(self.rules_text, "\n".join(rules))

    def _train_naive_bayes(self):
        test_size = float(self.test_size.get())
        smoothing = float(self.nb_smoothing.get())
        model_type = self.nb_model_type.get()
        seed = int(float(self.random_state.get()))

        # Check for negative values if multinomial
        if model_type == "multinomial":
            for col in self.feature_cols:
                if (self.pdf[col] < 0).any():
                    messagebox.showwarning(
                        "Peringatan",
                        f"Kolom '{col}' memiliki nilai negatif. Multinomial Naive Bayes membutuhkan nilai >= 0.\n"
                        "Otomatis beralih ke model type 'gaussian'."
                    )
                    model_type = "gaussian"
                    self.nb_model_type.set("gaussian")
                    break

        indexer = StringIndexer(inputCol=TARGET_COLUMN, outputCol="label", handleInvalid="skip")
        indexer_model = indexer.fit(self.df)
        indexed = indexer_model.transform(self.df)
        self.label_map = {i: label for i, label in enumerate(indexer_model.labels)}

        assembler = VectorAssembler(inputCols=self.feature_cols, outputCol="features", handleInvalid="skip")
        dataset = assembler.transform(indexed).select("features", "label", TARGET_COLUMN)

        train, test = dataset.randomSplit([1 - test_size, test_size], seed=seed)

        nb = NaiveBayes(
            labelCol="label",
            featuresCol="features",
            smoothing=smoothing,
            modelType=model_type
        )

        self.model = nb.fit(train)
        self.sklearn_model = None
        self.predictions = self.model.transform(test)

        evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
        evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

        self.accuracy = evaluator_acc.evaluate(self.predictions)
        self.f1 = evaluator_f1.evaluate(self.predictions)

        rows = self.predictions.select(TARGET_COLUMN, "label", "prediction").collect()
        self.pred_pdf = pd.DataFrame([r.asDict() for r in rows])

        cm = pd.crosstab(self.pred_pdf["label"], self.pred_pdf["prediction"], rownames=["Actual"], colnames=["Predicted"], dropna=False)

        text = []
        text.append("HASIL EVALUASI NAIVE BAYES (PySpark MLlib)")
        text.append("=" * 70)
        text.append(f"Algoritma   : Naive Bayes")
        text.append(f"Framework   : PySpark MLlib")
        text.append(f"Model Type  : {model_type}")
        text.append(f"Jumlah data : {len(self.pdf)}")
        text.append(f"Test size   : {test_size}")
        text.append(f"Smoothing   : {smoothing}")
        text.append(f"Accuracy    : {self.accuracy:.4f}")
        text.append(f"F1 Score    : {self.f1:.4f}")
        text.append("")
        text.append("LABEL MAP")
        text.append("-" * 70)
        for idx, label in self.label_map.items():
            text.append(f"{idx} = {label}")
        text.append("")
        text.append("CONFUSION MATRIX")
        text.append("-" * 70)
        text.append(cm.to_string())
        text.append("")
        text.append("INTERPRETASI")
        text.append("-" * 70)
        text.append("Naive Bayes mengasumsikan independensi antar fitur.")
        text.append(f"Model type '{model_type}' digunakan untuk kalkulasi probabilitas.")
        text.append("Model mengklasifikasikan berdasarkan probabilitas posterior tertinggi.")

        self.set_text(self.eval_text, "\n".join(text))

        # Model Info for Naive Bayes
        rules = []
        rules.append("NAIVE BAYES MODEL INFO")
        rules.append("=" * 70)
        rules.append(f"Model Type       : {model_type}")
        rules.append(f"Smoothing        : {smoothing}")
        rules.append(f"Jumlah fitur     : {len(self.feature_cols)}")
        rules.append(f"Fitur            : {', '.join(self.feature_cols)}")
        rules.append("")
        rules.append("PRIOR PROBABILITIES (Log)")
        rules.append("-" * 70)
        try:
            pi = self.model.pi.toArray()
            for idx, val in enumerate(pi):
                label = self.label_map.get(idx, str(idx))
                rules.append(f"  Class {label} (idx={idx}): log-prior = {val:.4f}, prior = {np.exp(val):.4f}")
        except Exception:
            rules.append("  (tidak tersedia untuk model type ini)")
        rules.append("")
        rules.append("CLASS CONDITIONAL LOG-LIKELIHOODS (Theta)")
        rules.append("-" * 70)
        try:
            theta = self.model.theta.toArray()
            for idx in range(theta.shape[0]):
                label = self.label_map.get(idx, str(idx))
                rules.append(f"  Class {label}:")
                for j, col in enumerate(self.feature_cols):
                    rules.append(f"    {col}: {theta[idx][j]:.4f}")
        except Exception:
            rules.append("  (tidak tersedia untuk model type ini)")
        rules.append("")
        rules.append("CATATAN")
        rules.append("-" * 70)
        rules.append("Naive Bayes menghitung P(class|fitur) berdasarkan teorema Bayes.")
        rules.append("Asumsi utama: semua fitur saling independen (naive assumption).")
        self.set_text(self.rules_text, "\n".join(rules))

    def show_visual(self):
        for w in self.visual_frame.winfo_children():
            w.destroy()

        algo_name = self.current_algorithm or self.algorithm_var.get()
        header = tk.Frame(self.visual_frame, bg="white")
        header.pack(fill="x", padx=12, pady=(12, 6))

        tk.Label(
            header,
            text=f"Visual Gallery — {algo_name}",
            bg="white",
            fg=PRIMARY,
            font=("Segoe UI", 18, "bold")
        ).pack(anchor="w")

        subtitle = "Upload dataset dan latih model, lalu buka visualisasi besar dari tombol di bawah."
        if self.pdf is not None:
            subtitle = f"Dataset aktif: {len(self.pdf)} baris | Fitur: {len(self.feature_cols)} | Target: {TARGET_COLUMN} | Algoritma: {algo_name}"
        tk.Label(
            header,
            text=subtitle,
            bg="white",
            fg="#64748b",
            font=("Segoe UI", 10)
        ).pack(anchor="w", pady=(2, 0))

        grid = tk.Frame(self.visual_frame, bg="white")
        grid.pack(fill="x", padx=12, pady=10)

        # Dynamic model info card
        model_info_icons = {"Decision Tree": "🌳", "KNN": "🔗", "Naive Bayes": "📐"}
        model_info_descs = {
            "Decision Tree": "Melihat aturan Decision Tree MLlib.",
            "KNN": "Melihat info model KNN (K, metric, fitur).",
            "Naive Bayes": "Melihat probabilitas prior & likelihood Naive Bayes.",
        }
        model_icon = model_info_icons.get(algo_name, "📋")
        model_desc = model_info_descs.get(algo_name, "Melihat info model klasifikasi.")

        items = [
            ("📊 Dashboard Visual Utama", "Ringkasan distribusi class, rata-rata fitur, dan scatter map.", self.show_dashboard_popup, PRIMARY),
            ("🥧 Distribusi Class Target", "Melihat komposisi class risiko akademik secara besar.", self.show_class_distribution_popup, "#16a34a"),
            ("⭐ Rata-rata Fitur Numerik", "Membaca profil fitur dominan pada dataset.", self.show_feature_summary_popup, "#7c3aed"),
            ("🗺 Feature Scatter Map", "Melihat sebaran dua fitur utama terhadap class.", self.show_scatter_popup, "#f97316"),
            ("▦ Confusion Matrix", "Melihat pola benar/salah prediksi model.", self.show_confusion_popup, "#0b3a63"),
            (f"{model_icon} Model Info ({algo_name})", model_desc, self.show_tree_rules_popup, "#dc2626"),
        ]

        for i, (title, desc, cmd, color) in enumerate(items):
            card = tk.Frame(grid, bg="#f8fafc", highlightthickness=1, highlightbackground="#cbd5e1")
            card.grid(row=i//3, column=i%3, sticky="nsew", padx=8, pady=8)
            grid.columnconfigure(i%3, weight=1)

            tk.Label(card, text=title, bg="#f8fafc", fg="#111827", font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=14, pady=(12, 4))
            tk.Label(card, text=desc, bg="#f8fafc", fg="#475569", font=("Segoe UI", 9), wraplength=285, justify="left").pack(anchor="w", padx=14, pady=(0, 10))
            tk.Button(card, text="Buka Visualisasi", command=cmd, bg=color, fg="white", relief="flat", font=("Segoe UI", 9, "bold"), cursor="hand2").pack(fill="x", padx=14, pady=(0, 14))

        info = tk.LabelFrame(self.visual_frame, text="Petunjuk Visual Gallery", bg="white", fg=PRIMARY, font=("Segoe UI", 10, "bold"))
        info.pack(fill="both", expand=True, padx=20, pady=(8, 16))

        message = (
            "1. Klik Upload Dataset CSV/XLSX.\n"
            "2. Pilih algoritma (Decision Tree / KNN / Naive Bayes).\n"
            "3. Klik Latih Model Klasifikasi.\n"
            "4. Buka visualisasi besar melalui kartu-kartu Visual Gallery.\n\n"
            "Desain bagian ini dibuat seperti contoh dashboard: tab utama bersih, visual detail muncul dalam popup besar."
        )
        if self.accuracy is not None and self.f1 is not None:
            message = (
                f"Model sudah dilatih: {algo_name}\n\n"
                f"Accuracy : {self.accuracy:.4f}\n"
                f"F1 Score : {self.f1:.4f}\n\n"
                "Gunakan tombol Dashboard Visual Utama, Confusion Matrix, dan Model Info untuk membaca hasil klasifikasi."
            )

        txt = tk.Text(info, wrap="word", bg="#f8fafc", fg="#111827", font=("Segoe UI", 11), padx=16, pady=14, height=6)
        txt.pack(fill="both", expand=True, padx=12, pady=12)
        txt.insert("1.0", message)
        txt.configure(state="disabled")

        self.notebook.select(self.tab_visual)

    def _require_data(self):
        if self.pdf is None:
            messagebox.showwarning("Data kosong", "Upload dataset terlebih dahulu.")
            return False
        return True

    def _require_model(self):
        if self.model is None and self.sklearn_model is None:
            messagebox.showwarning("Model belum ada", "Latih model klasifikasi terlebih dahulu.")
            return False
        return True

    def _open_visual_popup(self, title, draw_func, note):
        win = tk.Toplevel(self.root)
        win.title(title)
        win.geometry("1250x760")
        win.minsize(1050, 680)
        win.configure(bg=BG)
        win.transient(self.root)

        head = tk.Frame(win, bg=PRIMARY, height=78)
        head.pack(fill="x")
        head.pack_propagate(False)
        tk.Label(head, text=title, bg=PRIMARY, fg="white", font=("Segoe UI", 20, "bold")).pack(anchor="w", padx=22, pady=(13, 0))
        algo_name = self.current_algorithm or self.algorithm_var.get()
        tk.Label(head, text=f"Visual besar untuk membaca hasil klasifikasi {algo_name}.", bg=PRIMARY, fg="white", font=("Segoe UI", 9)).pack(anchor="w", padx=24)

        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=12)

        chart_card = tk.LabelFrame(body, text="Visualisasi", bg="white", fg="#111827", font=("Segoe UI", 10, "bold"))
        chart_card.pack(side="left", fill="both", expand=True)

        side = tk.LabelFrame(body, text="Interpretasi", bg="white", fg=PRIMARY, font=("Segoe UI", 10, "bold"), width=360)
        side.pack(side="right", fill="y", padx=(12, 0))
        side.pack_propagate(False)

        fig = Figure(figsize=(9.2, 5.7), dpi=100)
        draw_func(fig)
        canvas = FigureCanvasTkAgg(fig, chart_card)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        canvas.draw()

        txt = tk.Text(side, wrap="word", bg="#f8fafc", fg="#111827", font=("Segoe UI", 10), padx=12, pady=12)
        sy = ttk.Scrollbar(side, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sy.set)
        txt.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        sy.pack(side="right", fill="y", padx=(0, 8), pady=8)
        txt.insert("1.0", note)
        txt.configure(state="disabled")

    def show_dashboard_popup(self):
        if not self._require_data():
            return

        def draw(fig):
            ax1 = fig.add_subplot(221)
            counts = self.pdf[TARGET_COLUMN].value_counts()
            bars = ax1.bar(counts.index.astype(str), counts.values)
            ax1.set_title("Distribusi Class Target", fontweight="bold")
            ax1.tick_params(axis="x", rotation=10)
            for b in bars:
                ax1.text(b.get_x()+b.get_width()/2, b.get_height(), int(b.get_height()), ha="center", va="bottom", fontsize=9)

            ax2 = fig.add_subplot(222)
            f = self.feature_cols[0]
            means = self.pdf.groupby(TARGET_COLUMN)[f].mean().sort_values(ascending=False)
            bars = ax2.bar(means.index.astype(str), means.values)
            ax2.set_title(f"Rata-rata {f} per Class", fontweight="bold")
            ax2.tick_params(axis="x", rotation=10)
            for b in bars:
                ax2.text(b.get_x()+b.get_width()/2, b.get_height(), f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9)

            ax3 = fig.add_subplot(223)
            if len(self.feature_cols) >= 2:
                for cls in self.pdf[TARGET_COLUMN].astype(str).unique():
                    sub = self.pdf[self.pdf[TARGET_COLUMN].astype(str) == cls]
                    ax3.scatter(sub[self.feature_cols[0]], sub[self.feature_cols[1]], alpha=0.72, label=cls, s=34)
                ax3.set_title(f"{self.feature_cols[0]} vs {self.feature_cols[1]}", fontweight="bold")
                ax3.set_xlabel(self.feature_cols[0])
                ax3.set_ylabel(self.feature_cols[1])
                ax3.legend(fontsize=8)

            ax4 = fig.add_subplot(224)
            means_all = self.pdf[self.feature_cols].mean().sort_values()
            bars = ax4.barh(means_all.index.astype(str), means_all.values)
            ax4.set_title("Rata-rata Fitur Numerik", fontweight="bold")
            for b in bars:
                ax4.text(b.get_width(), b.get_y()+b.get_height()/2, f" {b.get_width():.2f}", va="center", fontsize=8)

            fig.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.10, wspace=0.28, hspace=0.42)

        note = (
            "Dashboard ini merangkum empat tampilan utama:\n\n"
            "• Distribusi class target untuk melihat keseimbangan data.\n"
            "• Rata-rata fitur pertama pada setiap class.\n"
            "• Scatter map dua fitur utama untuk melihat pola separasi.\n"
            "• Rata-rata seluruh fitur numerik.\n\n"
            "Semakin jelas pemisahan pola antar class, semakin mudah Decision Tree membentuk aturan klasifikasi."
        )
        self._open_visual_popup("Dashboard Visual Utama", draw, note)

    def show_class_distribution_popup(self):
        if not self._require_data():
            return

        def draw(fig):
            ax = fig.add_subplot(111)
            counts = self.pdf[TARGET_COLUMN].value_counts()
            bars = ax.bar(counts.index.astype(str), counts.values)
            ax.set_title("Distribusi Class Target", fontsize=15, fontweight="bold")
            ax.set_ylabel("Jumlah Data")
            total = counts.sum()
            for b in bars:
                val = int(b.get_height())
                ax.text(b.get_x()+b.get_width()/2, val, f"{val}\n({val/total*100:.1f}%)", ha="center", va="bottom", fontsize=10)
            fig.tight_layout()

        note = "Visual ini menunjukkan komposisi class target. Data yang terlalu tidak seimbang dapat membuat model lebih condong ke class mayoritas."
        self._open_visual_popup("Distribusi Class Target", draw, note)

    def show_feature_summary_popup(self):
        if not self._require_data():
            return

        def draw(fig):
            ax = fig.add_subplot(111)
            means = self.pdf[self.feature_cols].mean().sort_values()
            bars = ax.barh(means.index.astype(str), means.values)
            ax.set_title("Rata-rata Fitur Numerik", fontsize=15, fontweight="bold")
            ax.set_xlabel("Mean")
            for b in bars:
                ax.text(b.get_width(), b.get_y()+b.get_height()/2, f" {b.get_width():.2f}", va="center", fontsize=10)
            fig.tight_layout()

        note = "Visual ini membantu melihat skala rata-rata setiap fitur numerik yang digunakan sebagai input Decision Tree MLlib."
        self._open_visual_popup("Rata-rata Fitur Numerik", draw, note)

    def show_scatter_popup(self):
        if not self._require_data():
            return

        def draw(fig):
            ax = fig.add_subplot(111)
            if len(self.feature_cols) >= 2:
                xcol, ycol = self.feature_cols[0], self.feature_cols[1]
                for cls in self.pdf[TARGET_COLUMN].astype(str).unique():
                    sub = self.pdf[self.pdf[TARGET_COLUMN].astype(str) == cls]
                    ax.scatter(sub[xcol], sub[ycol], alpha=0.75, label=cls, s=42)
                ax.set_title(f"Feature Scatter Map: {xcol} vs {ycol}", fontsize=15, fontweight="bold")
                ax.set_xlabel(xcol)
                ax.set_ylabel(ycol)
                ax.legend(title=TARGET_COLUMN)
            else:
                ax.text(0.5, 0.5, "Minimal butuh dua fitur numerik.", ha="center", va="center")
            fig.tight_layout()

        note = "Scatter map menunjukkan sebaran dua fitur pertama berdasarkan class. Pola yang terpisah menandakan class lebih mudah dipelajari oleh Decision Tree."
        self._open_visual_popup("Feature Scatter Map", draw, note)

    def show_confusion_popup(self):
        if not self._require_model():
            return

        if self.pred_pdf is None:
            messagebox.showwarning("Prediksi belum ada", "Silakan latih model terlebih dahulu.")
            return

        cm = pd.crosstab(self.pred_pdf["label"], self.pred_pdf["prediction"], rownames=["Actual"], colnames=["Predicted"], dropna=False)

        def draw(fig):
            ax = fig.add_subplot(111)
            mat = cm.values
            im = ax.imshow(mat)
            ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks(range(len(cm.columns)))
            ax.set_yticks(range(len(cm.index)))
            ax.set_xticklabels([str(c) for c in cm.columns])
            ax.set_yticklabels([str(i) for i in cm.index])
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=12)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()

        note = (
            f"Accuracy: {self.accuracy:.4f}\n"
            f"F1 Score: {self.f1:.4f}\n\n"
            "Confusion matrix memperlihatkan jumlah prediksi benar dan salah. Nilai diagonal menunjukkan prediksi yang benar."
        )
        self._open_visual_popup("Confusion Matrix", draw, note)

    def show_tree_rules_popup(self):
        if not self._require_model():
            return

        algo = self.current_algorithm or self.algorithm_var.get()
        win = tk.Toplevel(self.root)
        win.title(f"Model Info: {algo}")
        win.geometry("1100x720")
        win.configure(bg=BG)
        win.transient(self.root)

        tk.Label(win, text=f"Model Info: {algo}", bg=PRIMARY, fg="white", font=("Segoe UI", 19, "bold"), padx=18, pady=14).pack(fill="x")

        frame = tk.Frame(win, bg="white")
        frame.pack(fill="both", expand=True, padx=12, pady=12)

        txt = tk.Text(frame, wrap="none", font=("Consolas", 10), bg="#f8fafc")
        sy = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        sx = ttk.Scrollbar(frame, orient="horizontal", command=txt.xview)
        txt.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        txt.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        # Retrieve text from the tab we already populated during training
        content = self.rules_text.get("1.0", "end-1c")
        txt.insert("1.0", content)
        txt.configure(state="disabled")

    def predict_popup(self):
        if not self._require_model():
            return

        algo = self.current_algorithm
        win = tk.Toplevel(self.root)
        win.title(f"Prediksi Data Baru ({algo})")
        win.geometry("460x560")
        win.configure(bg=BG)
        win.transient(self.root)

        tk.Label(win, text=f"Prediksi Class ({algo})", bg=PRIMARY, fg="white", font=("Segoe UI", 16, "bold"), pady=12).pack(fill="x")
        form = tk.Frame(win, bg=CARD_BG)
        form.pack(fill="both", expand=True, padx=18, pady=18)

        vars_input = {}
        defaults = self.pdf[self.feature_cols].mean(numeric_only=True).to_dict()

        for col in self.feature_cols:
            row = tk.Frame(form, bg=CARD_BG)
            row.pack(fill="x", pady=5)
            tk.Label(row, text=col, bg=CARD_BG, font=("Segoe UI", 9, "bold")).pack(side="left")
            var = tk.StringVar(value=f"{defaults.get(col, 0):.2f}")
            tk.Entry(row, textvariable=var, width=16).pack(side="right")
            vars_input[col] = var

        def run_predict():
            try:
                values = [float(vars_input[c].get()) for c in self.feature_cols]
                
                if algo == "KNN":
                    # Sklearn prediction
                    y_pred = self.sklearn_model.predict([values])[0]
                    label = self.label_map.get(y_pred, str(y_pred))
                else:
                    # PySpark prediction (Decision Tree, Naive Bayes)
                    pred_pdf = pd.DataFrame([values], columns=self.feature_cols)
                    pred_csv = os.path.join(tempfile.gettempdir(), "mllib_dashboard_predict_final.csv")
                    pred_pdf.to_csv(pred_csv, index=False)

                    sdf = self.spark.read.csv(pred_csv, header=True, inferSchema=True)
                    assembler = VectorAssembler(inputCols=self.feature_cols, outputCol="features", handleInvalid="skip")
                    row = self.model.transform(assembler.transform(sdf)).select("prediction").collect()[0]
                    pred = int(row["prediction"])
                    label = self.label_map.get(pred, str(pred))
                    
                messagebox.showinfo("Hasil Prediksi", f"Prediksi class:\n\n{str(label).upper()}")
            except Exception as e:
                messagebox.showerror("Prediksi Error", str(e))

        tk.Button(form, text="Prediksi Sekarang", command=run_predict, bg=GREEN, fg="white", relief="flat", font=("Segoe UI", 10, "bold"), height=2).pack(fill="x", pady=18)

    def reset_app(self):
        self.pdf = None
        self.df = None
        self.model = None
        self.sklearn_model = None
        self.predictions = None
        self.pred_pdf = None
        self.current_algorithm = None
        self.feature_cols = []
        self.file_path.set("")
        self.data_table.delete(*self.data_table.get_children())
        self.set_text(self.audit_text, "")
        self.set_text(self.eval_text, "")
        self.set_text(self.rules_text, "")
        for w in self.visual_frame.winfo_children():
            w.destroy()
        tk.Label(self.visual_frame, text="Visualisasi muncul setelah model dilatih.", bg="white", fg="#64748b", font=("Segoe UI", 13, "bold")).pack(expand=True)
        self.status_var.set("Aplikasi direset.")
        self.log("Reset aplikasi.")

    def log(self, text):
        if hasattr(self, "log_text"):
            now = datetime.now().strftime("%H:%M:%S")
            self.log_text.insert("end", f"[{now}] {text}\n")
            self.log_text.see("end")

    def on_close(self):
        try:
            if self.spark:
                self.spark.stop()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
