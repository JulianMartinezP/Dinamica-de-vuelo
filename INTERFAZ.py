import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os

from MATEMATICA import BtoV, run_ahrs

# ──────────────────────────────────────────────────────────────────────────────
#  Rutas por defecto para los CSVs
# ──────────────────────────────────────────────────────────────────────────────
# Se resuelven como rutas absolutas relativas al directorio del script,
# de modo que la interfaz funciona sin importar desde qué directorio se ejecute.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def _resolve_default(filename):
    """Retorna ruta absoluta si el archivo existe junto al script, si no el nombre solo."""
    abs_path = os.path.join(_SCRIPT_DIR, filename)
    return abs_path if os.path.isfile(abs_path) else filename

DEFAULT_IMU_PATH = _resolve_default("tello_imu_example.csv")
DEFAULT_GT_PATH  = _resolve_default("tello_ground_truth.csv")

# ──────────────────────────────────────────────────────────────────────────────
#  Fases del perfil de misión  (t_inicio, t_fin, etiqueta, color)
# ──────────────────────────────────────────────────────────────────────────────
MISSION_PHASES = [
    ( 0, 15, "Straight & Level", "#4CAF50"),
    (15, 30, "Coordinated Turn", "#2196F3"),
    (30, 40, "Climb",            "#FF9800"),
    (40, 50, "Descent",          "#F44336"),
    (50, 60, "Level Again",      "#9C27B0"),
]

# Cada cuántos pasos de datos se avanza la animación (decimación).
ANIM_STEP = 15

# Ángulos de vista iniciales (compartidos entre Tab 1 y Tab 2)
ELEV_INICIAL = 25
AZIM_INICIAL = 60

# Ventana principal
root = tk.Tk()
root.title("Task 1 & 2 – Attitude and Navigation Reference System")
root.geometry("1280x800")

notebook = ttk.Notebook(root)
notebook.pack(fill="both", expand=True)


# =============================================================================
#  GEOMETRÍA DEL AVIÓN (compartida entre Tab 1 y Tab 2)
# =============================================================================

def get_airplane_points(scale=8):
    """
    Segmentos del avión definidos en el frame Body.
    Convención Body: X = nariz, Y = ala derecha, Z = abajo del fuselaje.
    """
    s = scale
    return [
        # Fuselaje: de nariz (+X) a cola (-X)
        np.array([[ s*1.0,  0,      0    ], [-s*0.8,  0,      0    ]]),
        # Ala izquierda: del fuselaje hacia -Y
        np.array([[-s*0.1,  0,      0    ], [-s*0.1, -s,      0    ]]),
        # Ala derecha: del fuselaje hacia +Y
        np.array([[-s*0.1,  0,      0    ], [-s*0.1,  s,      0    ]]),
        # Deriva vertical: del fuselaje hacia -Z (arriba en body)
        np.array([[-s*0.6,  0,      0    ], [-s*0.6,  0,     -s*0.4]]),
    ]


def _build_C_nb(phi, theta, psi):

    cphi,   sphi   = np.cos(phi),   np.sin(phi)
    ctheta, stheta = np.cos(theta), np.sin(theta)
    cpsi,   spsi   = np.cos(psi),   np.sin(psi)

    # C_b/n (NED→Body)
    C_bn = np.array([
        [ ctheta*cpsi,                  ctheta*spsi,               -stheta      ],
        [ sphi*stheta*cpsi - cphi*spsi,  sphi*stheta*spsi + cphi*cpsi, sphi*ctheta ],
        [ cphi*stheta*cpsi + sphi*spsi,  cphi*stheta*spsi - sphi*cpsi, cphi*ctheta ]
    ], dtype=float)

    # C_n/b = C_b/n^T  (Body→NED)
    return C_bn.T


def draw_airplane(ax, psi, theta, phi, origin=(0, 0, 0), scale=8, color='darkorange'):

    # DCM Body → NED
    C_nb = _build_C_nb(phi, theta, psi)

    ox, oy, oz = origin   # oz ya es altitud (positivo hacia arriba = -pd)

    for seg in get_airplane_points(scale):
        # Rotar cada punto del segmento de Body a NED
        pts_ned = np.array([C_nb @ p for p in seg])
        # pts_ned[:,0] = Norte, pts_ned[:,1] = Este, pts_ned[:,2] = Down
        # El eje Z del plot es altitud = -Down, entonces: z_plot = -pts_ned[:,2]
        ax.plot(
            pts_ned[:, 0] + ox,    # Norte
            pts_ned[:, 1] + oy,    # Este
           -pts_ned[:, 2] + oz,    # Altitud = -Down
            color=color, linewidth=2.5
        )


# =============================================================================
#  TAB 1 – COORDINATE FRAMES (Task 1) — SIN MODIFICACIONES FUNCIONALES
# =============================================================================

tab1 = ttk.Frame(notebook)
notebook.add(tab1, text="  Task 1 – Coordinate Frames  ")

frame_main1 = tk.Frame(tab1)
frame_main1.pack(fill="both", expand=True)

fig1 = plt.figure(figsize=(7, 7))
ax1  = fig1.add_subplot(111, projection='3d')
canvas1 = FigureCanvasTkAgg(fig1, master=frame_main1)
canvas1.get_tk_widget().grid(row=0, column=0, rowspan=20, padx=10, pady=10)
ax1.view_init(elev=ELEV_INICIAL, azim=AZIM_INICIAL)

frame_right1 = tk.Frame(frame_main1)
frame_right1.grid(row=0, column=1, sticky="n")


def update1(val=None):
    """Actualiza la visualización 3D del Task 1 con los valores actuales."""
    try:
        vx = float(entry_vx.get())
        vy = float(entry_vy.get())
        vz = float(entry_vz.get())
    except ValueError:
        return

    psi   = np.radians(psi_slider.get())
    theta = np.radians(theta_slider.get())
    phi   = np.radians(phi_slider.get())

    velocidadesned, vel, alpha, beta, gamma, transmat = BtoV(vx, vy, vz, psi, theta, phi)

    elev_act = ax1.elev
    azim_act = ax1.azim
    ax1.cla()
    ax1.view_init(elev=elev_act, azim=azim_act)
    ax1.invert_zaxis()

    L = 15
    for vec, lbl, col in [([L,0,0],'N','gray'), ([0,L,0],'E','gray'), ([0,0,L],'D','gray')]:
        ax1.quiver(0,0,0, *vec, color=col, linewidth=1, arrow_length_ratio=0.1)
        ax1.text(*vec, lbl, color=col)

    ax1.quiver(0,0,0, vx,vy,vz, color='royalblue', linewidth=2,
               arrow_length_ratio=0.1, label='V_body')
    ax1.quiver(0,0,0, *velocidadesned, color='limegreen', linewidth=2,
               arrow_length_ratio=0.1, label='V_NED')

    # Avión en Task 1: dibuja sobre el axes con invert_zaxis(), por eso usamos
    # la función draw_airplane pero el axis tiene Z invertido → el offset ya es
    # NED Down.  Llamamos con origin=(0,0,0) y scale libre.
    scale_t1 = max(5, vel * 0.15)
    C_nb_t1  = _build_C_nb(phi, theta, psi)
    for seg in get_airplane_points(scale_t1):
        pts = np.array([C_nb_t1 @ p for p in seg])
        # En Tab1 el axis tiene invert_zaxis → eje Z = Down positivo hacia adentro
        # Simplemente usar pts[:,2] directo (Down en NED = Z del axis en Tab1)
        ax1.plot(pts[:, 0], pts[:, 1], pts[:, 2], color='darkorange', linewidth=2.5)

    lim = max(10, abs(vx), abs(vy), abs(vz), *np.abs(velocidadesned))
    ax1.set_xlim([-lim, lim]); ax1.set_ylim([-lim, lim]); ax1.set_zlim([lim, -lim])
    ax1.set_xlabel("North (X)"); ax1.set_ylabel("East (Y)"); ax1.set_zlabel("Down (Z)")
    ax1.legend(loc='upper left', fontsize=8)

    tm = transmat
    info_txt = (
        f"|V| = {vel:.2f} m/s        T_body→NED = [{tm[0,0]:7.2f}  {tm[0,1]:7.2f}  {tm[0,2]:7.2f}]\n"
        f"α = {alpha:.2f}°                           [{tm[1,0]:7.2f}  {tm[1,1]:7.2f}  {tm[1,2]:7.2f}]\n"
        f"β = {beta:.2f}°                           [{tm[2,0]:7.2f}  {tm[2,1]:7.2f}  {tm[2,2]:7.2f}]\n"
        f"γ = {gamma:.2f}°\n\n"
        f"V_NED = [{velocidadesned[0]:7.3f}, {velocidadesned[1]:7.3f}, {velocidadesned[2]:7.3f}] m/s"
    )
    label_info1.config(text=info_txt, font=("Courier", 10), justify="left")
    canvas1.draw()


# ── Widgets Task 1 ────────────────────────────────────────────────────────────

frame_inputs1 = tk.Frame(frame_right1)
frame_inputs1.pack(pady=5)

for col, (lbl, default) in enumerate([("u (vx)","50"), ("v (vy)","0"), ("w (vz)","0")]):
    tk.Label(frame_inputs1, text=lbl).grid(row=0, column=col*2)
    e = tk.Entry(frame_inputs1, width=6)
    e.insert(0, default)
    e.grid(row=0, column=col*2+1)
    if col == 0: entry_vx = e
    elif col == 1: entry_vy = e
    else: entry_vz = e

tk.Button(frame_right1, text="Actualizar", command=update1).pack(pady=5)

psi_slider   = tk.Scale(frame_right1, from_=0, to=360, orient=tk.HORIZONTAL,
                         label="Yaw ψ",   command=update1)
theta_slider = tk.Scale(frame_right1, from_=0, to=360, orient=tk.HORIZONTAL,
                         label="Pitch θ", command=update1)
phi_slider   = tk.Scale(frame_right1, from_=0, to=360, orient=tk.HORIZONTAL,
                         label="Roll ϕ",  command=update1)
for s in (psi_slider, theta_slider, phi_slider):
    s.pack(fill="x")


def case_straight():
    entry_vx.delete(0,tk.END); entry_vx.insert(0,"60")
    entry_vy.delete(0,tk.END); entry_vy.insert(0,"0")
    entry_vz.delete(0,tk.END); entry_vz.insert(0,"0")
    psi_slider.set(0); theta_slider.set(0); phi_slider.set(0); update1()

def case_climb():
    entry_vx.delete(0,tk.END); entry_vx.insert(0,"60")
    entry_vy.delete(0,tk.END); entry_vy.insert(0,"0")
    entry_vz.delete(0,tk.END); entry_vz.insert(0,"-15")
    psi_slider.set(0); theta_slider.set(15); phi_slider.set(0); update1()

def case_turn():
    entry_vx.delete(0,tk.END); entry_vx.insert(0,"50")
    entry_vy.delete(0,tk.END); entry_vy.insert(0,"-10")
    entry_vz.delete(0,tk.END); entry_vz.insert(0,"0")
    psi_slider.set(30); theta_slider.set(0); phi_slider.set(25); update1()

frame_cases1 = tk.Frame(frame_right1)
frame_cases1.pack(pady=5)
tk.Button(frame_cases1, text="Case A: Straight & Level", command=case_straight).grid(row=0, column=0, padx=2)
tk.Button(frame_cases1, text="Case B: Climb",            command=case_climb).grid(row=0, column=1, padx=2)
tk.Button(frame_cases1, text="Case C: Turn",             command=case_turn).grid(row=0, column=2, padx=2)

tk.Button(frame_right1, text="Regresar a Vista Inicial",
          command=lambda: (ax1.view_init(elev=ELEV_INICIAL, azim=AZIM_INICIAL), canvas1.draw())).pack(pady=5)

label_info1 = tk.Label(frame_right1, text="", font=("Courier", 10), justify="left")
label_info1.pack(pady=10)

update1()


# =============================================================================
#  TAB 2 – AHRS & NAVIGATION (Task 2)
# =============================================================================

tab2 = ttk.Frame(notebook)
notebook.add(tab2, text="  Task 2 – AHRS & Navigation  ")

# ── Estado de la animación ────────────────────────────────────────────────────
anim_state = {
    'data'              : None,
    'frames'            : [],
    'frame_idx'         : 0,
    'static_lines'      : 0,    # líneas estáticas en ax_gt3d (GT + avión)
    'static_lines_ins'  : 0,    # líneas estáticas en ax_3d  (INS + avión)
    'xlim'              : (-1, 1),
    'ylim'              : (-1, 1),
    'zlim'              : (-1, 1),
    'ins_xlim'          : (-1, 1),
    'ins_ylim'          : (-1, 1),
    'ins_zlim'          : (-1, 1),
    'vline_euler'       : None,
    'vline_vel'         : None,
    'dot_2d'            : None,
    'debounce_id'       : None,
}

# ── Panel de control superior ─────────────────────────────────────────────────
ctrl_frame = tk.Frame(tab2, bd=1, relief=tk.RIDGE)
ctrl_frame.pack(fill="x", padx=8, pady=4)

tk.Label(ctrl_frame, text="IMU CSV:").grid(row=0, column=0, sticky="e", padx=4)
imu_var = tk.StringVar(value=DEFAULT_IMU_PATH)
tk.Entry(ctrl_frame, textvariable=imu_var, width=35).grid(row=0, column=1)
tk.Button(ctrl_frame, text="…",
          command=lambda: imu_var.set(filedialog.askopenfilename(filetypes=[("CSV","*.csv")]))).grid(row=0, column=2)

tk.Label(ctrl_frame, text="GT CSV:").grid(row=0, column=3, sticky="e", padx=4)
gt_var = tk.StringVar(value=DEFAULT_GT_PATH)
tk.Entry(ctrl_frame, textvariable=gt_var, width=35).grid(row=0, column=4)
tk.Button(ctrl_frame, text="…",
          command=lambda: gt_var.set(filedialog.askopenfilename(filetypes=[("CSV","*.csv")]))).grid(row=0, column=5)

tk.Button(ctrl_frame, text="▶  Ejecutar Simulación", bg="#1565C0", fg="white",
          font=("Arial", 10, "bold"),
          command=lambda: run_task2()).grid(row=0, column=6, padx=10)

# ── Barra de control: slider de tiempo ───────────────────────────────────────
anim_frame = tk.Frame(tab2, bd=1, relief=tk.RIDGE)
anim_frame.pack(fill="x", padx=8, pady=2)


tk.Label(anim_frame, text="Tiempo:", font=("Arial", 10)).grid(row=0, column=1, padx=(12, 2))
time_var = tk.IntVar(value=0)
time_slider = tk.Scale(anim_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                        variable=time_var, length=550, state=tk.DISABLED,
                        showvalue=0,
                        command=lambda v: anim_seek(int(v)))
time_slider.grid(row=0, column=2, padx=4)

label_time  = tk.Label(anim_frame, text="t = 0.00 s", font=("Courier", 10), width=12)
label_phase = tk.Label(anim_frame, text="",           font=("Arial",  9, "bold"), width=20)
label_time.grid(row=0, column=3, padx=8)
label_phase.grid(row=0, column=4, padx=4)

# ── Área de gráficas ──────────────────────────────────────────────────────────
paned = tk.PanedWindow(tab2, orient=tk.HORIZONTAL, sashwidth=4)
paned.pack(fill="both", expand=True, padx=8, pady=2)

frame_3d = tk.Frame(paned)
frame_2d = tk.Frame(paned)
paned.add(frame_3d, stretch="always")
paned.add(frame_2d, stretch="always")

# Canvas 3D: dos subplots apilados verticalmente
#   ax_3d   (arriba) → trayectoria INS con escala del drift
#   ax_gt3d (abajo)  → Ground Truth con escala real + avión animado
# Tener escalas separadas es fundamental: el INS diverge ~1500 m mientras
# el GT real solo cubre ~30 m.  En un axes compartido el GT sería invisible.
fig_3d = plt.figure(figsize=(8, 7))
fig_3d.patch.set_facecolor('#1e1e2e')
ax_3d   = fig_3d.add_subplot(2, 1, 1, projection='3d')   # INS
ax_gt3d = fig_3d.add_subplot(2, 1, 2, projection='3d')   # GT + avión
ax_3d.set_facecolor('#1e1e2e')
ax_gt3d.set_facecolor('#1e1e2e')
canvas_3d = FigureCanvasTkAgg(fig_3d, master=frame_3d)
canvas_3d.get_tk_widget().pack(fill="both", expand=True)

# Canvas 2D: Euler + velocidades + trayectoria INS 2D + trayectoria GT 2D
# Se usan 4 subplots para que el GT tenga su propia escala (no aplastada por
# el drift del INS que puede llegar a ~1500 m vs ~27 m del GT real).
fig_2d = plt.figure(figsize=(5, 8))
fig_2d.patch.set_facecolor('#1e1e2e')
ax_euler = fig_2d.add_subplot(4, 1, 1)
ax_vel   = fig_2d.add_subplot(4, 1, 2)
ax_pos2d = fig_2d.add_subplot(4, 1, 3)   # INS (escala de drift)
ax_gt2d  = fig_2d.add_subplot(4, 1, 4)   # GT (escala real ~30 m)
for _ax in (ax_euler, ax_vel, ax_pos2d, ax_gt2d):
    _ax.set_facecolor('#2a2a3e')
fig_2d.tight_layout(pad=2.0)
canvas_2d = FigureCanvasTkAgg(fig_2d, master=frame_2d)
canvas_2d.get_tk_widget().pack(fill="both", expand=True)

# ── Leyenda de fases ──────────────────────────────────────────────────────────
legend_frame = tk.Frame(tab2)
legend_frame.pack(fill="x", padx=8)
tk.Label(legend_frame, text="Fases: ", font=("Arial", 9, "bold")).pack(side="left")
for (t0, t1, lbl, col) in MISSION_PHASES:
    c = tk.Canvas(legend_frame, width=14, height=14, bg=col, bd=0, highlightthickness=0)
    c.pack(side="left", padx=(6,1), pady=2)
    tk.Label(legend_frame, text=f"{lbl} ({t0}–{t1}s)", font=("Arial", 9)).pack(side="left", padx=(0,8))


# =============================================================================
#  Funciones auxiliares
# =============================================================================

def _phase_color(t_val):
    for (t0, t1, _, col) in MISSION_PHASES:
        if t0 <= t_val < t1:
            return col
    return "#9E9E9E"


def _phase_label(t_val):
    for (t0, t1, lbl, _) in MISSION_PHASES:
        if t0 <= t_val < t1:
            return lbl
    return ""


# =============================================================================
#  run_task2 – procesa datos y dibuja gráficas estáticas de fondo
# =============================================================================

def run_task2():
    """
    Ejecuta el AHRS con los CSVs indicados, dibuja todas las gráficas
    (incluyendo el ground truth si está disponible) y prepara la animación.
    """
    anim_stop()

    imu_path = imu_var.get()

    # Resolver ruta IMU: buscar en orden: tal cual → relativa al script → cwd
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for candidate in [imu_path,
                      os.path.join(script_dir, os.path.basename(imu_path)),
                      os.path.join(os.getcwd(),  os.path.basename(imu_path))]:
        if os.path.isfile(candidate):
            imu_path = candidate
            break
    if not os.path.isfile(imu_path):
        messagebox.showerror("Error", f"No se encontró el archivo IMU:\n{imu_var.get()}")
        return

    # Resolver ruta GT: buscar en este orden:
    #   1. Tal cual como está escrita
    #   2. Relativa al directorio del script
    #   3. Relativa al directorio del archivo IMU (más probable)
    #   4. Relativa al directorio de trabajo actual
    gt_raw   = gt_var.get()
    imu_dir  = os.path.dirname(os.path.abspath(imu_path))
    gt_path  = None
    for candidate in [
        gt_raw,
        os.path.join(script_dir, os.path.basename(gt_raw)),
        os.path.join(imu_dir,    os.path.basename(gt_raw)),
        os.path.join(os.getcwd(), os.path.basename(gt_raw)),
    ]:
        if os.path.isfile(candidate):
            gt_path = candidate
            break

    # ── Procesar datos con AHRS ───────────────────────────────────────────────
    d = run_ahrs(imu_path, gt_path)
    anim_state['data'] = d

    t      = d['time']
    phi    = d['phi'];   theta = d['theta'];  psi = d['psi']
    pn     = d['pn'];    pe    = d['pe'];     pd  = d['pd']
    vn     = d['vn'];    ve    = d['ve'];     vd  = d['vd']
    alt    = -pd   # altitud positiva hacia arriba (para el eje Z del plot 3D)

    # Ground truth disponible?
    has_gt = len(d.get('gt_pn', [])) > 0
    if has_gt:
        gt_pn = d['gt_pn']
        gt_pe = d['gt_pe']
        # gt_pd está en Down (pd NED) → altitud = -gt_pd
        gt_alt = -d['gt_pd']

    # ── Frames de animación ───────────────────────────────────────────────────
    N      = len(t)
    frames = list(range(0, N, ANIM_STEP))
    if frames[-1] != N - 1:
        frames.append(N - 1)
    anim_state['frames']    = frames
    anim_state['frame_idx'] = 0

    time_slider.config(to=len(frames) - 1, showvalue=0)
    time_var.set(0)

    # ── Limpiar ejes ──────────────────────────────────────────────────────────
    for _ax in (ax_3d, ax_gt3d, ax_euler, ax_vel, ax_pos2d, ax_gt2d):
        _ax.cla()

    # ─────────────────────────────────────────────────────────────────────────
    #  Gráfica 1a: Trayectoria 3D INS (escala del drift, sin avión)
    # ─────────────────────────────────────────────────────────────────────────
    ax_3d.set_facecolor('#1e1e2e')
    for (t0, t1, phase_lbl, col) in MISSION_PHASES:
        mask = (t >= t0) & (t <= t1)
        if mask.any():
            ax_3d.plot(pn[mask], pe[mask], alt[mask],
                       color=col, linewidth=1.5, alpha=0.75, label=phase_lbl)
    ax_3d.scatter(pn[0],  pe[0],  alt[0],  color='lime', s=40, zorder=5)
    ax_3d.scatter(pn[-1], pe[-1], alt[-1], color='red',  s=40, zorder=5)

    ax_3d.set_xlabel("North [m]", color='white', fontsize=7)
    ax_3d.set_ylabel("East [m]",  color='white', fontsize=7)
    ax_3d.set_zlabel("Alt [m]",   color='white', fontsize=7)
    ax_3d.set_title("INS puro – drift acumulado", color='white', fontsize=9, pad=4)
    ax_3d.legend(fontsize=6, loc='upper left', facecolor='#1e1e2e', labelcolor='white')
    ax_3d.tick_params(colors='white', labelsize=6)
    ax_3d.view_init(elev=ELEV_INICIAL, azim=AZIM_INICIAL)

    # Límites del INS
    margin_ins = 5.0
    ins_xlim = (pn.min()  - margin_ins, pn.max()  + margin_ins)
    ins_ylim = (pe.min()  - margin_ins, pe.max()  + margin_ins)
    ins_zlim = (alt.min() - margin_ins, alt.max() + margin_ins)
    ax_3d.set_xlim(ins_xlim)
    ax_3d.set_ylim(ins_ylim)
    ax_3d.set_zlim(ins_zlim)

    # Guardar límites y líneas estáticas del INS para la animación
    anim_state['ins_xlim'] = ins_xlim
    anim_state['ins_ylim'] = ins_ylim
    anim_state['ins_zlim'] = ins_zlim
    anim_state['static_lines_ins'] = len(ax_3d.lines)

    # ─────────────────────────────────────────────────────────────────────────
    #  Gráfica 1b: Ground Truth 3D (escala real) + avión animado
    # ─────────────────────────────────────────────────────────────────────────
    ax_gt3d.set_facecolor('#1e1e2e')
    if has_gt:
        gt_t = d.get('gt_t', np.linspace(t[0], t[-1], len(gt_pn)))
        for (t0, t1, phase_lbl, col) in MISSION_PHASES:
            mask_gt = (gt_t >= t0) & (gt_t <= t1)
            if mask_gt.any():
                ax_gt3d.plot(gt_pn[mask_gt], gt_pe[mask_gt], gt_alt[mask_gt],
                             color=col, linewidth=2.0, alpha=0.9, label=phase_lbl)
        ax_gt3d.scatter(gt_pn[0],  gt_pe[0],  gt_alt[0],
                        color='lime', s=50, zorder=6, marker='o', label='Inicio')
        ax_gt3d.scatter(gt_pn[-1], gt_pe[-1], gt_alt[-1],
                        color='red',  s=50, zorder=6, marker='s', label='Fin')
        ax_gt3d.legend(fontsize=6, loc='upper left', facecolor='#1e1e2e', labelcolor='white')
    else:
        ax_gt3d.text2D(0.5, 0.5, 'Ground Truth no disponible',
                       ha='center', va='center', color='gray',
                       transform=ax_gt3d.transAxes, fontsize=9)
    ax_gt3d.set_xlabel("North [m]", color='white', fontsize=7)
    ax_gt3d.set_ylabel("East [m]",  color='white', fontsize=7)
    ax_gt3d.set_zlabel("Alt [m]",   color='white', fontsize=7)
    ax_gt3d.set_title("Ground Truth – trayectoria real (con avión animado)",
                      color='white', fontsize=9, pad=4)
    ax_gt3d.tick_params(colors='white', labelsize=6)
    ax_gt3d.view_init(elev=ELEV_INICIAL, azim=AZIM_INICIAL)

    # Límites del GT (escala real ~30 m) — el avión se animará aquí
    if has_gt:
        margin_gt = 3.0
        gt_xlim = (gt_pn.min()  - margin_gt, gt_pn.max()  + margin_gt)
        gt_ylim = (gt_pe.min()  - margin_gt, gt_pe.max()  + margin_gt)
        gt_zlim = (gt_alt.min() - margin_gt, gt_alt.max() + margin_gt)
    else:
        gt_xlim = ins_xlim; gt_ylim = ins_ylim; gt_zlim = ins_zlim
    ax_gt3d.set_xlim(gt_xlim)
    ax_gt3d.set_ylim(gt_ylim)
    ax_gt3d.set_zlim(gt_zlim)

    # Guardar límites para la animación (el avión va en ax_gt3d)
    anim_state['xlim'] = gt_xlim
    anim_state['ylim'] = gt_ylim
    anim_state['zlim'] = gt_zlim
    # static_lines cuenta las líneas en ax_gt3d (donde vive el avión)
    anim_state['static_lines'] = len(ax_gt3d.lines)

    # ─────────────────────────────────────────────────────────────────────────
    #  Gráfica 2: Ángulos de Euler
    # ─────────────────────────────────────────────────────────────────────────
    ax_euler.set_facecolor('#2a2a3e')
    for (t0, t1, _, col) in MISSION_PHASES:
        ax_euler.axvspan(t0, t1, alpha=0.12, color=col)
    ax_euler.plot(t, phi,   color='#FF6B6B', linewidth=1.3, label='Roll φ')
    ax_euler.plot(t, theta, color='#4ECDC4', linewidth=1.3, label='Pitch θ')
    ax_euler.plot(t, psi,   color='#FFE66D', linewidth=1.3, label='Yaw ψ')
    ax_euler.set_xlabel("Tiempo [s]", color='white', fontsize=8)
    ax_euler.set_ylabel("Ángulo [°]", color='white', fontsize=8)
    ax_euler.set_title("Ángulos de Euler – Perfil de Misión", color='white', fontsize=9)
    ax_euler.legend(fontsize=7, facecolor='#1e1e2e', labelcolor='white')
    ax_euler.tick_params(colors='white')
    ax_euler.grid(alpha=0.2)
    anim_state['vline_euler'] = ax_euler.axvline(x=0, color='white',
                                                  linewidth=1.5, linestyle='--', alpha=0.8)

    # ─────────────────────────────────────────────────────────────────────────
    #  Gráfica 3: Velocidades NED
    # ─────────────────────────────────────────────────────────────────────────
    ax_vel.set_facecolor('#2a2a3e')
    for (t0, t1, _, col) in MISSION_PHASES:
        ax_vel.axvspan(t0, t1, alpha=0.08, color=col)
    ax_vel.plot(t, vn, color='#4CAF50', linewidth=1.3, label='Vn (Norte)')
    ax_vel.plot(t, ve, color='#2196F3', linewidth=1.3, label='Ve (Este)')
    ax_vel.plot(t, vd, color='#FF9800', linewidth=1.3, label='Vd (Abajo)')
    ax_vel.set_xlabel("Tiempo [s]", color='white', fontsize=8)
    ax_vel.set_ylabel("Vel [m/s]",  color='white', fontsize=8)
    ax_vel.set_title("Velocidades NED", color='white', fontsize=9)
    ax_vel.legend(fontsize=7, facecolor='#1e1e2e', labelcolor='white')
    ax_vel.tick_params(colors='white')
    ax_vel.grid(alpha=0.2)
    anim_state['vline_vel'] = ax_vel.axvline(x=0, color='white',
                                              linewidth=1.5, linestyle='--', alpha=0.8)

    # ─────────────────────────────────────────────────────────────────────────
    #  Gráfica 4: Trayectoria INS 2D (vista cenital, escala del drift)
    # ─────────────────────────────────────────────────────────────────────────
    ax_pos2d.set_facecolor('#2a2a3e')
    for (t0, t1, _, col) in MISSION_PHASES:
        mask = (t >= t0) & (t <= t1)
        if mask.any():
            ax_pos2d.plot(pe[mask], pn[mask], color=col, linewidth=1.5, alpha=0.75)
    ax_pos2d.set_xlabel("East [m]",  color='white', fontsize=7)
    ax_pos2d.set_ylabel("North [m]", color='white', fontsize=7)
    ax_pos2d.set_title("Trayectoria 2D – INS (drift acumulado)",
                        color='white', fontsize=8)
    ax_pos2d.tick_params(colors='white', labelsize=6)
    ax_pos2d.grid(alpha=0.2)
    # Punto que sigue la posición actual del avión en el INS
    anim_state['dot_2d'], = ax_pos2d.plot([], [], 'o', color='white', markersize=5, zorder=10)

    # ─────────────────────────────────────────────────────────────────────────
    #  Gráfica 5: Ground Truth 2D (escala real, independiente del INS)
    #  Se dibuja SIEMPRE en su propio subplot → nunca aplastada por el drift
    # ─────────────────────────────────────────────────────────────────────────
    ax_gt2d.set_facecolor('#2a2a3e')
    if has_gt:
        # Colorear el GT también por fases según el tiempo del GT
        gt_t = d.get('gt_t', np.linspace(t[0], t[-1], len(gt_pn)))
        for (t0, t1, phase_lbl, col) in MISSION_PHASES:
            mask_gt = (gt_t >= t0) & (gt_t <= t1)
            if mask_gt.any():
                ax_gt2d.plot(gt_pe[mask_gt], gt_pn[mask_gt],
                             color=col, linewidth=2.0, alpha=0.9)
        # Marcadores inicio / fin
        ax_gt2d.scatter(gt_pe[0],  gt_pn[0],  color='lime', s=50, zorder=6,
                        marker='o', label='Inicio')
        ax_gt2d.scatter(gt_pe[-1], gt_pn[-1], color='red',  s=50, zorder=6,
                        marker='s', label='Fin')
        ax_gt2d.legend(fontsize=6, facecolor='#1e1e2e', labelcolor='white')
    else:
        ax_gt2d.text(0.5, 0.5, 'Ground Truth no disponible',
                     ha='center', va='center', color='gray',
                     transform=ax_gt2d.transAxes, fontsize=8)
    ax_gt2d.set_xlabel("East [m]",  color='white', fontsize=7)
    ax_gt2d.set_ylabel("North [m]", color='white', fontsize=7)
    ax_gt2d.set_title("Trayectoria 2D – Ground Truth (escala real)",
                       color='white', fontsize=8)
    ax_gt2d.tick_params(colors='white', labelsize=6)
    ax_gt2d.grid(alpha=0.2)
    ax_gt2d.set_aspect('equal', 'datalim')

    fig_3d.tight_layout(pad=1.5)
    fig_2d.tight_layout(pad=2.0)
    canvas_3d.draw()
    canvas_2d.draw()

    # Habilitar controles
    time_slider.config(state=tk.NORMAL)

    # Mostrar frame inicial
    _draw_frame(0)


# =============================================================================
#  _draw_frame – actualiza el avión y los indicadores para el frame dado
# =============================================================================

def _draw_frame(frame_idx):

    d      = anim_state['data']
    frames = anim_state['frames']
    if d is None or not frames:
        return

    idx = frames[min(frame_idx, len(frames) - 1)]

    t_val   = d['time'][idx]
    phi_r   = np.radians(d['phi'][idx])
    theta_r = np.radians(d['theta'][idx])
    psi_r   = np.radians(d['psi'][idx])
    pn_val  = d['pn'][idx]
    pe_val  = d['pe'][idx]
    alt_val = -d['pd'][idx]   # altitud = -Down
    has_gt_local = len(d.get('gt_pn', [])) > 0

    # ── Actualizaciones baratas (inmediatas) ──────────────────────────────────
    label_time.config(text=f"t = {t_val:.2f} s")
    label_phase.config(text=_phase_label(t_val), fg=_phase_color(t_val))

    if anim_state['vline_euler'] is not None:
        anim_state['vline_euler'].set_xdata([t_val, t_val])
    if anim_state['vline_vel'] is not None:
        anim_state['vline_vel'].set_xdata([t_val, t_val])
    if anim_state['dot_2d'] is not None:
        anim_state['dot_2d'].set_data([pe_val], [pn_val])

    canvas_2d.draw_idle()

    # ── Redibujado 3D con debounce ────────────────────────────────────────────
    if anim_state.get('debounce_id'):
        root.after_cancel(anim_state['debounce_id'])

    def _do_3d():
        """
        Render 3D diferido: dibuja el avión en AMBAS gráficas 3D.
          - ax_3d   (INS): avión en la posición calculada por el INS puro.
          - ax_gt3d (GT):  avión en la posición del Ground Truth interpolada
                           al tiempo actual (actitud siempre del AHRS).
        """
        d_local = anim_state['data']

        # ── Avión en ax_3d (INS) ──────────────────────────────────────────────
        n_static_ins = anim_state['static_lines_ins']
        while len(ax_3d.lines) > n_static_ins:
            ax_3d.lines[-1].remove()

        # Escala proporcional al rango del INS (~1500 m → avión ~75 m)
        rng_ins = max(
            abs(anim_state['ins_xlim'][1] - anim_state['ins_xlim'][0]),
            abs(anim_state['ins_ylim'][1] - anim_state['ins_ylim'][0]),
            1.0
        )
        scale_ins = max(rng_ins * 0.05, 1.0)

        draw_airplane(ax_3d, psi_r, theta_r, phi_r,
                      origin=(pn_val, pe_val, alt_val),
                      scale=scale_ins, color='darkorange')

        ax_3d.set_xlim(anim_state['ins_xlim'])
        ax_3d.set_ylim(anim_state['ins_ylim'])
        ax_3d.set_zlim(anim_state['ins_zlim'])

        # ── Avión en ax_gt3d (GT) ─────────────────────────────────────────────
        n_static_gt = anim_state['static_lines']
        while len(ax_gt3d.lines) > n_static_gt:
            ax_gt3d.lines[-1].remove()

        # Escala proporcional al rango del GT (~30 m → avión ~1.5 m)
        rng_gt = max(
            abs(anim_state['xlim'][1] - anim_state['xlim'][0]),
            abs(anim_state['ylim'][1] - anim_state['ylim'][0]),
            1.0
        )
        scale_gt = max(rng_gt * 0.05, 0.5)

        # Posición del GT interpolada al tiempo actual
        if has_gt_local and len(d_local.get('gt_pn', [])) > 0:
            gt_t_local = d_local.get('gt_t',
                         np.linspace(d_local['time'][0], d_local['time'][-1],
                                     len(d_local['gt_pn'])))
            gt_pn_i  = float(np.interp(t_val, gt_t_local, d_local['gt_pn']))
            gt_pe_i  = float(np.interp(t_val, gt_t_local, d_local['gt_pe']))
            gt_alt_i = float(np.interp(t_val, gt_t_local, -d_local['gt_pd']))
        else:
            gt_pn_i, gt_pe_i, gt_alt_i = pn_val, pe_val, alt_val

        draw_airplane(ax_gt3d, psi_r, theta_r, phi_r,
                      origin=(gt_pn_i, gt_pe_i, gt_alt_i),
                      scale=scale_gt, color='darkorange')

        ax_gt3d.set_xlim(anim_state['xlim'])
        ax_gt3d.set_ylim(anim_state['ylim'])
        ax_gt3d.set_zlim(anim_state['zlim'])

        canvas_3d.draw_idle()

    anim_state['debounce_id'] = root.after(80, _do_3d)


# =============================================================================
#  Controles de animación
# =============================================================================

def anim_stop():
    """Resetea la animación al frame 0 y cancela renders pendientes."""
    if anim_state.get('debounce_id'):
        root.after_cancel(anim_state['debounce_id'])
        anim_state['debounce_id'] = None
    anim_state['frame_idx'] = 0
    if anim_state['data'] is not None:
        _draw_frame(0)


def anim_seek(frame_idx):
    """Salta al frame indicado por el slider."""
    if anim_state['data'] is None:
        return
    anim_state['frame_idx'] = frame_idx
    _draw_frame(frame_idx)


# =============================================================================
#  Arranque automático si los archivos por defecto están disponibles
# =============================================================================

if os.path.isfile(DEFAULT_IMU_PATH):
    run_task2()

root.mainloop()
