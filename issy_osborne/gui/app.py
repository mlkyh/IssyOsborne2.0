from __future__ import annotations

"""
Graphical User Interface
========================

This module implements the main application window.

The graphical interface is intentionally separated from the numerical model.

Main components
---------------
Params
    Stores all user-defined parameters.

IssyOsborneEngine
    Coordinates initial profile generation and transient calculations.

PlotManager
    Generates all graphical representations.

Profile
    Stores an initial film-thickness profile.

Results
    Stores the complete transient simulation results.

Workflow
--------
User input
    ↓
Params
    ↓
IssyOsborneEngine
    ↓
Results
    ↓
PlotManager
    ↓
Displayed figures

The GUI is responsible for user interaction, parameter management, plotting,
import/export actions and status messages. It does not implement the physical
model itself.
"""

import csv
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

# Try to use the Tk-compatible Matplotlib backend.
# If TkAgg is not available, fall back to a non-interactive backend.
try:
    matplotlib.use("TkAgg")
except ImportError:
    matplotlib.use("Agg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from issy_osborne.core.engine import IssyOsborneEngine
from issy_osborne.core.params import Params
from issy_osborne.core.results import Profile
from issy_osborne.io.csv_io import export_profile_csv, export_results_csv, read_profile_file
from issy_osborne.plotting.plot_manager import PlotManager
from issy_osborne.utils.math_utils import automatic_time_step


class IssyOsborneApp(tk.Tk):
    """Main graphical user interface.

    Responsibilities
    ----------------
    - Collect user-defined parameters.
    - Build and update graphical controls.
    - Launch profile generation and transient calculations.
    - Display numerical results and plots.
    - Import and export profiles, results and figures.

    Design philosophy
    -----------------
    This class does not implement the numerical model.

    Numerical calculations are delegated to:

        IssyOsborneEngine

    Plot generation is delegated to:

        PlotManager

    This keeps the interface code separate from the calculation code.
    """

    def __init__(self):
        """Create and initialize the application window.

        Initialization sequence
        -----------------------
        1. Create the main Tk window.
        2. Create default calculation parameters.
        3. Create the calculation engine.
        4. Build menus, controls, plots and tables.
        5. Initialize derived-value displays.

        No numerical calculation is performed at this stage.
        """
        super().__init__()

        # Main window configuration.
        self.title("IssyOsborne 2.0")
        self.geometry("1320x820")
        self.minsize(1080, 700)

        # Default model parameters and calculation engine.
        self.params = Params()
        self.engine = IssyOsborneEngine(self.params)

        # Dictionary mapping parameter names to Tk variables.
        self.vars: dict[str, tk.Variable] = {}

        # Internal flag used to avoid recursive updates when GUI fields are
        # modified programmatically.
        self._updating_controls = False

        self._build_menu()
        self._build_ui()
        self._refresh_derived_labels(clear=True)

    # ------------------------------------------------------------------
    # Menu construction
    # ------------------------------------------------------------------
    def _build_menu(self):
        """Build the application menu bar."""
        menubar = tk.Menu(self)

        # File menu: main calculation and import/export actions.
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Calculer", command=self.run_calculation)
        file_menu.add_separator()
        file_menu.add_command(label="Importer profil initial CSV…", command=self.import_profile)
        file_menu.add_command(label="Exporter résultats CSV…", command=self.export_results)
        file_menu.add_command(label="Exporter profil initial CSV…", command=self.export_initial_profile)
        file_menu.add_separator()
        file_menu.add_command(
            label="Exporter graph Overview en PDF…",
            command=lambda: self.export_graph_pdf("overview"),
        )
        
        file_menu.add_command(
            label="Exporter tous les graphs en PDF…",
            command=lambda: self.export_graph_pdf("all"),
        )
        file_menu.add_separator()
        file_menu.add_command(label="Quitter", command=self.destroy)
        menubar.add_cascade(label="Fichier", menu=file_menu)

        # Tools menu: utility actions.
        tools_menu = tk.Menu(menubar, tearoff=False)
        tools_menu.add_command(
            label="Recalculer seulement le profil initial",
            command=self.calculate_profile_only,
        )
        tools_menu.add_command(
            label="Restaurer les paramètres par défaut",
            command=self.reset_defaults,
        )
        menubar.add_cascade(label="Outils", menu=tools_menu)

        self.config(menu=menubar)

    # ------------------------------------------------------------------
    # User interface construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        """Build the complete graphical interface.

        Layout structure
        ----------------
        Left panel:
            Parameter definition and calculation controls.

        Right panel:
            Plots, tables and graphical results.

        Tabs
        ----
        Main settings:
            Motion parameters and curve-range options.

        Input profile:
            Contact/material values and initial-profile controls.

        Option settings:
            Starvation and roughness options.

        Derived values:
            Computed physical quantities.
        """
        outer = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True)

        control = ttk.Frame(outer, padding=8)
        display = ttk.Frame(outer, padding=4)
        outer.add(control, weight=0)
        outer.add(display, weight=1)

        ttk.Label(
            control,
            text="IssyOsborne 2.0",
            font=("Helvetica", 14, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        # Parameter notebook in the left panel.
        nb = ttk.Notebook(control)
        nb.pack(fill=tk.BOTH, expand=True)

        main = ttk.Frame(nb, padding=8)
        inp = ttk.Frame(nb, padding=8)
        opt = ttk.Frame(nb, padding=8)
        out = ttk.Frame(nb, padding=8)

        nb.add(main, text="Main settings")
        nb.add(inp, text="Input profile")
        nb.add(opt, text="Option settings")
        nb.add(out, text="Derived values")

        # Motion parameters.
        self._fieldset(
            main,
            "Mouvement imposé    〉 x(t)=δ sin(2π f · t)",
            [
                ("u0", "Velocity amplitude u0 (mm/s)"),
                ("tau", "Acceleration time τ (s)"),
                ("deltat", "Time step Δt (s)"),
                ("ntau", "Decelerations/Accelerations"),
                ("freq", "Frequency, f (Hz)"),
                ("delta", "Sliding amplitude, δ (mm)"),
            ],
        )
        self._add_check(main, "frequency_mode", "Frequency mode")
        self._add_check(main, "auto_timestep", "Auto time step Δt = τ/20")

        # Plot range options.
        self._fieldset(
            main,
            "Curves range",
            [
                ("nmin", "From"),
                ("nmax", "To"),
            ],
        )
        self._add_check(main, "hide_range", "Only displays curves on selected range")

        # Contact and material parameters.
        self._fieldset(
            inp,
            "Contact et matériau",
            [
                ("rb", "Ball radius (mm)"),
                ("fn", "Load (N)"),
                ("ebille", "E ball (GPa)"),
                ("eplan", "E flat (GPa)"),
                ("nubille", "ν ball"),
                ("nuplan", "ν flat"),
                ("eta0", "Viscosity η0 (Pa·s)"),
                ("alpha", "Piezoviscosity α (1/GPa)"),
            ],
        )

        # Initial profile controls.
        self._fieldset(
            inp,
            "Profil initial",
            [
                ("np_points", "Size (points)"),
                ("rdist", "Interval +/-"),
                ("ctest", "Continuity test step"),
            ],
        )
        self._add_check(inp, "auto_profile", "Auto. calculated initial profile h(x,0)")

        row = ttk.Frame(inp)
        row.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(
            row,
            text="Calculation",
            command=self.calculate_profile_only,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(
            row,
            text="Import profile",
            command=self.import_profile,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X)

        # Starvation and roughness options.
        self._fieldset(
            opt,
            "Starvation / Hersey",
            [
                ("rstar", "R*a roughness (nm)"),
                ("hzero", "H Extrême starvation (nm)"),
            ],
        )
        self._add_check(opt, "hersey_rstar", "Roughness dependence")
        self._add_check(opt, "starv_on", "Cavitation wake crossover starvation")

        # Derived values displayed after a calculation.
        self.derived_vars = {}
        for key, label in [
            ("b", "Contact radius b (µm)"),
            ("hcen", "Moes-Venner hcen (m)"),
            ("hmin", "Calculated hmin (m)"),
            ("PH", "Hertz pressure PH (Pa)"),
            ("NH", "Hersey number"),
            ("NHlimit", "Transition Hersey number"),
            ("Sigma", "Sigma"),
            ("COF", "Contact overlap factor"),
            ("Nt", "Time points Nt"),
            ("Xm", "Xm"),
        ]:
            line = ttk.Frame(out)
            line.pack(fill=tk.X, pady=1)

            ttk.Label(line, text=label, width=27).pack(side=tk.LEFT)

            v = tk.StringVar(value="—")
            self.derived_vars[key] = v
            ttk.Label(line, textvariable=v, anchor="e").pack(
                side=tk.RIGHT,
                fill=tk.X,
                expand=True,
            )

        # Main action buttons.
        actions = ttk.Frame(control)
        actions.pack(fill=tk.X, pady=8)
        ttk.Button(
            actions,
            text="〉Start",
            command=self.run_calculation,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            actions,
            text="Export CSV",
            command=self.export_results,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            actions,
            text="Export PDF",
            command=lambda: self.export_graph_pdf("overview"),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Progress and status area.
        self.progress = ttk.Progressbar(control, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(0, 5))

        self.status = ttk.Label(control, text="Prêt", wraplength=360)
        self.status.pack(fill=tk.X)

        # Plot notebook in the right panel.
        self.plot_nb = ttk.Notebook(display)
        self.plot_nb.pack(fill=tk.BOTH, expand=True)

        # Overview figure: profiles, central thickness, velocity and waterfall.
        self.fig_overview = Figure(figsize=(9, 7), dpi=100)
        self.ax_profiles = self.fig_overview.add_subplot(221)
        self.ax_center = self.fig_overview.add_subplot(222)
        self.ax_velocity = self.fig_overview.add_subplot(223)
        self.ax_water = self.fig_overview.add_subplot(224)
        self._add_figure_tab("Overview", self.fig_overview)

        # Initial profile figure.
        self.fig_initial = Figure(figsize=(7, 5), dpi=100)
        self.ax_initial = self.fig_initial.add_subplot(111)
        self._add_figure_tab("Initial_Profile", self.fig_initial)

        # Editable initial-profile table.
        table_frame = ttk.Frame(self.plot_nb)
        self.plot_nb.add(table_frame, text="T0 table")

        toolbar = ttk.Frame(table_frame)
        toolbar.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Button(
            toolbar,
            text="Apply table to initial profile",
            command=self.apply_table_profile,
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            toolbar,
            text="Import profile",
            command=self.import_profile,
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            toolbar,
            text="Export initial profile",
            command=self.export_initial_profile,
        ).pack(side=tk.LEFT)
        ttk.Label(
            toolbar,
            text="Double-click X or h(x,0) to edit",
            foreground="#555",
        ).pack(side=tk.RIGHT)

        self.table = ttk.Treeview(
            table_frame,
            columns=("i", "x", "h"),
            show="headings",
            height=25,
        )

        for col, text, width in [
            ("i", "Point", 70),
            ("x", "X", 130),
            ("h", "h(x,0) nm", 150),
        ]:
            self.table.heading(col, text=text)
            self.table.column(col, width=width, anchor="e")

        vs = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.table.yview)
        self.table.configure(yscrollcommand=vs.set)
        self.table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vs.pack(side=tk.RIGHT, fill=tk.Y)

        # Double-click editing for table cells.
        self.table.bind("<Double-1>", self._edit_table_cell)

        # Open the input-profile tab by default.
        nb.select(inp)

        # Attach callbacks to all GUI variables.  Any user edit can update
        # dependent fields such as u0, tau and deltat.
        for var in self.vars.values():
            try:
                var.trace_add("write", lambda *_: self._on_control_changed())
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Generic widget helpers
    # ------------------------------------------------------------------
    def _add_figure_tab(self, title, fig):
        """Add a Matplotlib figure as a new tab.

        Each figure receives:
        - a Tk canvas;
        - a standard Matplotlib navigation toolbar.
        """
        frame = ttk.Frame(self.plot_nb)
        self.plot_nb.add(frame, text=title)

        canvas = FigureCanvasTkAgg(fig, frame)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=tk.X)

        # Store the canvas on the figure object for later redraws.
        fig.canvas_ref = canvas

    def _fieldset(self, parent, title, fields):
        """Create a labeled group of parameter entry fields.

        Parameters
        ----------
        parent:
            Parent Tk widget.

        title:
            Label displayed around the group.

        fields:
            List of `(parameter_name, display_label)` pairs.
        """
        lf = ttk.LabelFrame(parent, text=title, padding=8)
        lf.pack(fill=tk.X, pady=(0, 8))

        for i, (name, label) in enumerate(fields):
            ttk.Label(lf, text=label).grid(row=i, column=0, sticky="w", pady=2)

            v = tk.StringVar(value=str(getattr(self.params, name)))
            self.vars[name] = v

            ttk.Entry(lf, textvariable=v, width=14).grid(
                row=i,
                column=1,
                sticky="ew",
                pady=2,
            )

        lf.columnconfigure(1, weight=1)

    def _add_check(self, parent, name, label):
        """Create a checkbox linked to a boolean parameter."""
        v = tk.BooleanVar(value=bool(getattr(self.params, name)))
        self.vars[name] = v
        ttk.Checkbutton(parent, text=label, variable=v).pack(anchor="w", pady=2)

    # ------------------------------------------------------------------
    # Parameter synchronization
    # ------------------------------------------------------------------
    def _on_control_changed(self):
        """Update dependent GUI fields when user inputs change.

        This method is mainly used to keep the motion parameters consistent:

        - frequency mode:
            u0 and tau are computed from f and delta;

        - automatic time step:
            deltat is computed from tau.
        """
        if self._updating_controls:
            return

        try:
            self._updating_controls = True

            fm = bool(self.vars.get("frequency_mode", tk.BooleanVar(value=False)).get())
            auto_dt = bool(self.vars.get("auto_timestep", tk.BooleanVar(value=False)).get())

            if fm:
                freq = float(self.vars["freq"].get())
                delta = float(self.vars["delta"].get())

                if freq > 0:
                    tau = 1 / (4 * freq)
                    self.vars["u0"].set(f"{2 * math.pi * freq * delta:.12g}")
                    self.vars["tau"].set(f"{tau:.12g}")

                    if auto_dt:
                        self.vars["deltat"].set(f"{automatic_time_step(tau):.12g}")

            elif auto_dt:
                tau = float(self.vars["tau"].get())

                if tau > 0:
                    self.vars["deltat"].set(f"{automatic_time_step(tau):.12g}")

        except Exception:
            # During typing, fields may temporarily contain invalid values.
            # The final validation is done before a calculation starts.
            pass

        finally:
            self._updating_controls = False

    def _sync_params(self):
        """Transfer GUI values into the Params object.

        All entry fields and checkboxes are converted into numerical or boolean
        values and stored in `self.params`.

        Basic consistency checks are performed before launching a calculation.
        """
        for name, var in self.vars.items():
            current = getattr(self.params, name)

            if isinstance(current, bool):
                setattr(self.params, name, bool(var.get()))
            elif isinstance(current, int):
                setattr(self.params, name, int(float(var.get())))
            else:
                setattr(self.params, name, float(var.get()))

        if self.params.np_points < 10:
            raise ValueError("Size (points) doit être >= 10.")
        if self.params.tau <= 0 or self.params.deltat <= 0:
            raise ValueError("τ et Δt doivent être strictement positifs.")
        if self.params.ctest <= 0:
            raise ValueError("Continuity test step doit être strictement positif.")
        if self.params.u0 == 0:
            raise ValueError("u0 ne doit pas être nul.")

    def _push_params_to_ui(self):
        """Copy parameter values back into the GUI fields.

        This is used after automatic updates, profile import or reset.
        """
        self._updating_controls = True

        try:
            for name, var in self.vars.items():
                value = getattr(self.params, name)
                var.set(bool(value) if isinstance(var, tk.BooleanVar) else str(value))
        finally:
            self._updating_controls = False

    def _refresh_derived_labels(self, clear=False):
        """Update displayed derived quantities.

        If `clear` is True, all labels are reset to an em dash.
        """
        if clear:
            for v in getattr(self, "derived_vars", {}).values():
                v.set("—")
            return

        for key, v in self.derived_vars.items():
            val = self.engine.derived.get(key)

            if val is None:
                v.set("—")
            elif isinstance(val, int):
                v.set(str(val))
            else:
                v.set(f"{float(val):.6g}")

    # ------------------------------------------------------------------
    # Status helpers
    # ------------------------------------------------------------------
    def _set_busy(self, text):
        """Show a busy state while a task is running."""
        self.status.config(text=text)
        self.progress.start(12)
        self.update_idletasks()

    def _set_idle(self, text):
        """Stop the busy indicator and display a final status message."""
        self.progress.stop()
        self.status.config(text=text)
        self.update_idletasks()

    # ------------------------------------------------------------------
    # Calculation actions
    # ------------------------------------------------------------------
    def calculate_profile_only(self):
        """Compute only the initial film-thickness profile.

        This does not run the transient solver.

        Typical use cases:
        - check input parameters;
        - inspect h(x, 0);
        - populate the editable profile table;
        - export or manually edit the initial profile.
        """
        try:
            self._sync_params()
            self._set_busy("Calcul du profil initial…")

            self.engine = IssyOsborneEngine(self.params)
            profile = self.engine.build_profile()

            self._plot_initial(profile)
            self._fill_table(profile)
            self._refresh_derived_labels()

            self._set_idle("Profil initial calculé.")

        except Exception as exc:
            self.progress.stop()
            messagebox.showerror("Erreur", str(exc))
            self.status.config(text="Erreur")

    def run_calculation(self):
        """Run the complete simulation.

        Workflow
        --------
        1. Read parameters from the GUI.
        2. Build or reuse the initial profile.
        3. Run the transient solver.
        4. Update plots.
        5. Update derived-value labels and status text.
        """
        try:
            self._sync_params()
            self._set_busy("Calcul complet en cours…")

            # If auto-profile is disabled, keep any imported or table-edited
            # profile already stored in the engine.
            imported_profile = self.engine.profile if not self.params.auto_profile else None

            self.engine = IssyOsborneEngine(self.params)

            if imported_profile is not None:
                self.engine.profile = imported_profile

            results = self.engine.run()

            self._push_params_to_ui()
            self._plot_all(results)
            self._refresh_derived_labels()

            d = self.engine.derived
            self._set_idle(
                f"Terminé. Nt={d['Nt']}, b={d['b']:.4g} µm, "
                f"NH={d['NH']:.3e}, Σ={d['Sigma']:.4g}, COF={d['COF']:.4g}"
            )

        except Exception as exc:
            self.progress.stop()
            messagebox.showerror("Erreur de calcul", str(exc))
            self.status.config(text="Erreur")

    # ------------------------------------------------------------------
    # Profile import, edition and export
    # ------------------------------------------------------------------
    def import_profile(self):
        """Import an initial profile from a text or CSV file.

        The imported profile becomes the active profile and automatic profile
        generation is disabled.
        """
        path = filedialog.askopenfilename(
            title="Importer profil initial",
            filetypes=[("Profils texte/CSV", "*.csv *.txt *.dat"), ("Tous", "*.*")],
        )

        if not path:
            return

        try:
            profile = read_profile_file(path)

            self.engine.profile = profile
            self.params.auto_profile = False
            self.params.np_points = int(len(profile.x))
            self.params.rdist = float(max(abs(profile.x.min()), abs(profile.x.max())))

            self._push_params_to_ui()
            self._plot_initial(profile)
            self._fill_table(profile)

            self.status.config(text=f"Profil importé: {len(profile.x)} points")

        except Exception as exc:
            messagebox.showerror("Import impossible", str(exc))

    def _edit_table_cell(self, event):
        """Enable in-place edition of the initial-profile table.

        Only the X and h columns are editable. The point index is read-only.
        """
        region = self.table.identify("region", event.x, event.y)

        if region != "cell":
            return

        row_id = self.table.identify_row(event.y)
        col_id = self.table.identify_column(event.x)

        # Do not edit the point index column.
        if not row_id or col_id == "#1":
            return

        col_index = int(col_id[1:]) - 1
        bbox = self.table.bbox(row_id, col_id)

        if not bbox:
            return

        x, y, w, h = bbox
        values = list(self.table.item(row_id, "values"))

        entry = ttk.Entry(self.table)
        entry.insert(0, values[col_index])
        entry.select_range(0, tk.END)
        entry.focus_set()
        entry.place(x=x, y=y, width=w, height=h)

        def commit(_=None):
            """Validate and store the edited table value."""
            try:
                float(entry.get())
            except ValueError:
                messagebox.showerror("Valeur invalide", "La cellule doit contenir un nombre.")
                entry.destroy()
                return

            values[col_index] = entry.get()
            self.table.item(row_id, values=values)
            entry.destroy()

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)
        entry.bind("<Escape>", lambda _=None: entry.destroy())

    def _table_profile(self):
        """Build a Profile object from the editable table content."""
        xs, hs = [], []

        for item in self.table.get_children():
            vals = self.table.item(item, "values")

            if len(vals) >= 3:
                xs.append(float(vals[1]))
                hs.append(float(vals[2]))

        import numpy as np

        x = np.asarray(xs, dtype=float)
        h = np.asarray(hs, dtype=float)

        mask = np.isfinite(x) & np.isfinite(h)
        x, h = x[mask], h[mask]

        if len(x) < 10:
            raise ValueError("La table doit contenir au moins 10 lignes valides.")

        order = np.argsort(x)

        return Profile(x=x[order], h=h[order], derived={"table_profile": True})

    def apply_table_profile(self):
        """Use the editable table as the active initial profile."""
        try:
            profile = self._table_profile()

            self.engine.profile = profile
            self.params.auto_profile = False
            self.params.np_points = int(len(profile.x))
            self.params.rdist = float(max(abs(profile.x.min()), abs(profile.x.max())))

            self._push_params_to_ui()
            self._plot_initial(profile)
            self._fill_table(profile)

            self.status.config(
                text=f"Profil initial appliqué depuis la table: {len(profile.x)} points"
            )

        except Exception as exc:
            messagebox.showerror("Table invalide", str(exc))

    def export_initial_profile(self):
        """Export the current table profile to CSV."""
        path = filedialog.asksaveasfilename(
            title="Exporter le profil initial",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )

        if not path:
            return

        try:
            profile = self._table_profile()
            export_profile_csv(profile, path)
            self.status.config(text=f"Profil initial exporté: {path}")

        except Exception as exc:
            messagebox.showerror("Export impossible", str(exc))

    # ------------------------------------------------------------------
    # Result and figure export
    # ------------------------------------------------------------------
    def export_results(self):
        """Export numerical simulation results as CSV files."""
        try:
            if self.engine.results is None:
                raise RuntimeError("Lancez d'abord le calcul.")

            directory = filedialog.askdirectory(title="Dossier d'export CSV")

            if not directory:
                return

            export_results_csv(self.engine.results, directory)
            messagebox.showinfo("Export", f"CSV exportés dans:\n{directory}")

        except Exception as exc:
            messagebox.showerror("Erreur export", str(exc))

    def export_graph_pdf(self, which: str = "overview"):
        """Export one or several figures as PDF files.

        Parameters
        ----------
        which:
            - "overview": export the overview figure;
            - "waterfall": export the dedicated waterfall figure;
            - "all": export overview, initial profile and waterfall.
        """
        try:
            if which == "all":
                directory = filedialog.askdirectory(title="Dossier d'export PDF")

                if not directory:
                    return

                from pathlib import Path

                d = Path(directory)
                d.mkdir(parents=True, exist_ok=True)

                self.fig_overview.savefig(d / "overview.pdf", format="pdf", bbox_inches="tight")
                self.fig_initial.savefig(d / "initial_profile.pdf", format="pdf", bbox_inches="tight")

                self.status.config(text=f"Graphs PDF exportés dans: {directory}")
                return

            default_name = "overview.pdf"

            path = filedialog.asksaveasfilename(
                title="Exporter le graph en PDF",
                defaultextension=".pdf",
                initialfile=default_name,
                filetypes=[("PDF", "*.pdf")],
            )

            if not path:
                return

            fig = self.fig_overview
            fig.savefig(path, format="pdf", bbox_inches="tight")

            self.status.config(text=f"Graph PDF exporté: {path}")

        except Exception as exc:
            messagebox.showerror("Export PDF impossible", str(exc))

    # ------------------------------------------------------------------
    # Reset and plotting
    # ------------------------------------------------------------------
    def reset_defaults(self):
        """Restore default parameters and reset derived-value labels."""
        self.params = Params()
        self.engine = IssyOsborneEngine(self.params)

        self._push_params_to_ui()
        self._refresh_derived_labels(clear=True)

        self.status.config(text="Paramètres par défaut restaurés.")

    def _plot_initial(self, profile):
        """Update the initial-profile figure."""
        PlotManager.plot_initial(self.ax_initial, profile)
        self.fig_initial.tight_layout()
        self.fig_initial.canvas_ref.draw_idle()

    def _fill_table(self, profile, max_rows=2000):
        """Fill the editable table with profile data.

        For very large profiles, only a subsampled view is inserted in the table
        to keep the GUI responsive.
        """
        for row in self.table.get_children():
            self.table.delete(row)

        step = max(1, len(profile.x) // max_rows)

        for i in range(0, len(profile.x), step):
            self.table.insert(
                "",
                tk.END,
                values=(i, f"{profile.x[i]:.8g}", f"{profile.h[i]:.8g}"),
            )

    def _plot_all(self, results):
        """Update all graphical outputs after a full calculation.

        Updated views
        -------------
        - Initial profile.
        - Transient profiles.
        - Central film-thickness evolution.
        - Velocity history.
        - Waterfall plot.
        """
        if self.engine.profile is not None:
            self._plot_initial(self.engine.profile)
            self._fill_table(self.engine.profile)

        # Rebuild the overview figure from scratch to avoid accumulated
        # colorbars or layout artifacts after several calculations.
        self.fig_overview.clear()
        self.ax_profiles = self.fig_overview.add_subplot(221)
        self.ax_center = self.fig_overview.add_subplot(222)
        self.ax_velocity = self.fig_overview.add_subplot(223)
        self.ax_water = self.fig_overview.add_subplot(224)

        PlotManager.plot_profiles(self.ax_profiles, results, self.params)
        PlotManager.plot_center(self.ax_center, results, self.params)
        PlotManager.plot_velocity(self.ax_velocity, results, self.params)
        PlotManager.plot_waterfall(
            self.ax_water,
            self.fig_overview,
            results,
            self.params,
            with_colorbar=True,
        )

        self.fig_overview.subplots_adjust(
            left=0.08,
            right=0.88,
            bottom=0.08,
            top=0.93,
            wspace=0.35,
            hspace=0.35,
        )
        self.fig_overview.canvas_ref.draw_idle()

    def run(self):
        """Start the Tk event loop."""
        self.mainloop()
