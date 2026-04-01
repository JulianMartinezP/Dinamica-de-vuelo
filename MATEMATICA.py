"""
Transformacioncoordenadas2_FIXED.py
=====================================
Módulo de transformación de coordenadas y AHRS para el Tello drone.

Contiene:
  - BtoV  : Transforma velocidades del frame Body al frame NED usando la DCM
             C_b/n (Body-to-NED).  También calcula ángulos aerodinámicos.
  - run_ahrs : Implementa el AHRS (Attitude and Heading Reference System) e INS
               (Inertial Navigation System) usando integración de giroscopios y
               acelerómetros.  Sigue el diagrama de bloques del Task 2.

Convenciones:
  - Ángulos de Euler en el orden ZYX: ψ (yaw), θ (pitch), φ (roll)
  - Frame NED: North-East-Down (X=Norte, Y=Este, Z=Abajo)
  - Frame Body: X=nariz, Y=ala derecha, Z=abajo del fuselaje
  - Gravedad: g = +9.81 m/s² en la dirección Down (eje Z del NED)
"""

import numpy as np
import pandas as pd

# Constante de gravedad
GRAVITY = 9.81  # m/s²


# =============================================================================
#  BtoV – Transformación Body → NED
# =============================================================================

def BtoV(vx, vy, vz, psi, theta, phi):
    """
    Transforma un vector de velocidad del frame Body al frame NED.

    Parámetros
    ----------
    vx, vy, vz : componentes de velocidad en el frame Body [m/s]
    psi        : ángulo de guiñada  (yaw)   [rad]
    theta      : ángulo de cabeceo  (pitch) [rad]
    phi        : ángulo de alabeo   (roll)  [rad]

    Retorna
    -------
    velocidadesned : velocidad en NED [m/s]
    vel            : módulo de la velocidad [m/s]
    alpha          : ángulo de ataque [°]
    beta           : ángulo de derrape [°]
    gamma          : ángulo de trayectoria de vuelo [°]
    transmat       : DCM Body→NED (C_n/b = C_b/n^T)
    """
    # ── DCM Body→NED: C_n/b = (Rz·Ry·Rx)^T ──────────────────────────────────
    # La DCM C_b/n transforma vectores de NED a Body:
    #   C_b/n = Rx(φ) · Ry(θ) · Rz(ψ)
    # La transpuesta C_n/b transforma de Body a NED.

    cphi, sphi     = np.cos(phi),   np.sin(phi)
    ctheta, stheta = np.cos(theta), np.sin(theta)
    cpsi,  spsi    = np.cos(psi),   np.sin(psi)

    # C_b/n (NED → Body)
    C_bn = np.array([
        [ ctheta*cpsi,               ctheta*spsi,              -stheta      ],
        [ sphi*stheta*cpsi - cphi*spsi, sphi*stheta*spsi + cphi*cpsi, sphi*ctheta ],
        [ cphi*stheta*cpsi + sphi*spsi, cphi*stheta*spsi - sphi*cpsi, cphi*ctheta ]
    ], dtype=float)

    # C_n/b = C_b/n^T  (Body → NED)
    transmat = C_bn.T

    velocidades    = np.array([vx, vy, vz])
    velocidadesned = transmat @ velocidades   # llevar al frame NED

    # Ángulos aerodinámicos (calculados en el frame Body)
    vel   = np.linalg.norm(velocidades)
    alpha = np.degrees(np.arctan2(vz, vx))
    beta  = np.degrees(np.arcsin(np.clip(vy / (vel + 1e-12), -1, 1)))
    gamma = np.degrees(np.arcsin(np.clip(-velocidadesned[2] / (vel + 1e-12), -1, 1)))

    return velocidadesned, vel, alpha, beta, gamma, transmat


# =============================================================================
#  Funciones auxiliares del AHRS
# =============================================================================

def _calculate_H(phi, theta):
    """
    Calcula la matriz cinemática H(φ,θ) que relaciona las tasas de Euler con
    las tasas angulares del Body:

        [φ̇]   [1  sin(φ)tan(θ)   cos(φ)tan(θ) ] [p]
        [θ̇] = [0  cos(φ)         -sin(φ)       ] [q]
        [ψ̇]   [0  sin(φ)/cos(θ)  cos(φ)/cos(θ) ] [r]

    Parámetros
    ----------
    phi   : roll  [rad]
    theta : pitch [rad]

    Retorna
    -------
    H : matriz 3×3
    """
    sphi  = np.sin(phi)
    cphi  = np.cos(phi)
    ttheta = np.tan(theta)
    # Evitar singularidad en θ = ±90° (gimbal lock)
    ctheta_safe = np.cos(theta) + 1e-12

    return np.array([
        [1,  sphi * ttheta,          cphi * ttheta         ],
        [0,  cphi,                  -sphi                  ],
        [0,  sphi / ctheta_safe,     cphi / ctheta_safe    ]
    ], dtype=float)


def _calculate_C_bn(phi, theta, psi):
    """
    Calcula la DCM C_b/n (NED → Body) a partir de los ángulos de Euler ZYX.

    Convención: rotación Rz(ψ) → Ry(θ) → Rx(φ)

    Parámetros
    ----------
    phi, theta, psi : ángulos de Euler [rad]

    Retorna
    -------
    C_bn : matriz DCM 3×3 que transforma vectores de NED a Body
    """
    cphi,  sphi  = np.cos(phi),   np.sin(phi)
    ctheta, stheta = np.cos(theta), np.sin(theta)
    cpsi,  spsi  = np.cos(psi),   np.sin(psi)

    return np.array([
        [ ctheta*cpsi,               ctheta*spsi,              -stheta      ],
        [ sphi*stheta*cpsi - cphi*spsi, sphi*stheta*spsi + cphi*cpsi, sphi*ctheta ],
        [ cphi*stheta*cpsi + sphi*spsi, cphi*stheta*spsi - sphi*cpsi, cphi*ctheta ]
    ], dtype=float)


# =============================================================================
#  run_ahrs – Algoritmo AHRS + INS
# =============================================================================

def run_ahrs(imu_path, gt_path):
    """
    Ejecuta el AHRS (Attitude Heading Reference System) e INS puro sobre los
    datos IMU del Tello drone.

    Algoritmo (sigue el diagrama de bloques del Task 2):
    ─────────────────────────────────────────────────────
    1. Leer giroscopios (p, q, r) y acelerómetros (ax, ay, az) del CSV.
    2. BLOQUE ACTITUD:
       a. Calcular la matriz cinemática H(φ, θ).
       b. Multiplicar H × [p, q, r]^T para obtener [φ̇, θ̇, ψ̇].
       c. Integrar numericamente para obtener [φ, θ, ψ].
       d. Calcular la DCM C_b/n(φ, θ, ψ) y su transpuesta C_n/b.
    3. BLOQUE NAVEGACIÓN:
       a. Rotar la medición del acelerómetro al frame NED: a_ned = C_n/b · a_body
       b. Compensar la gravedad en NED: a_ned[2] += g  (el Tello reporta az ≈ −g en reposo)
       c. Integrar para obtener velocidades NED (vN, vE, vD).
       d. Integrar para obtener posición NED (pN, pE, pD).
    4. Cargar ground truth si se especifica la ruta.

    Parámetros
    ----------
    imu_path : ruta al CSV del IMU del Tello
    gt_path  : (opcional) ruta al CSV de trayectoria real

    Retorna
    -------
    res : dict con claves:
          'time', 'phi', 'theta', 'psi'         → actitud [°]
          'vn', 've', 'vd'                       → velocidades NED [m/s]
          'pn', 'pe', 'pd'                       → posición NED [m]
          'gt_pn', 'gt_pe', 'gt_pd'             → ground truth NED [m]
    """
    # ── Leer IMU ──────────────────────────────────────────────────────────────
    df = pd.read_csv(imu_path)
    t       = df['time_s'].values
    p_rate  = df['gyro_p_rad_s'].values    # tasa de roll  [rad/s]
    q_rate  = df['gyro_q_rad_s'].values    # tasa de pitch [rad/s]
    r_rate  = df['gyro_r_rad_s'].values    # tasa de yaw   [rad/s]
    ax      = df['accel_x_m_s2'].values    # accel X body  [m/s²]
    ay      = df['accel_y_m_s2'].values    # accel Y body  [m/s²]
    az      = df['accel_z_m_s2'].values    # accel Z body  [m/s²]

    N = len(t)

    # ── Condiciones iniciales ─────────────────────────────────────────────────
    phi, theta, psi = 0.0, 0.0, 0.0   # ángulos de Euler [rad]
    v_n, v_e, v_d   = 0.0, 0.0, 0.0   # velocidades NED  [m/s]
    p_n, p_e, p_d   = 0.0, 0.0, 0.0   # posición NED     [m]

    # ── Preparar arrays de salida ─────────────────────────────────────────────
    res = {
        'time'  : t,
        'phi'   : np.zeros(N),
        'theta' : np.zeros(N),
        'psi'   : np.zeros(N),
        'vn'    : np.zeros(N),
        've'    : np.zeros(N),
        'vd'    : np.zeros(N),
        'pn'    : np.zeros(N),
        'pe'    : np.zeros(N),
        'pd'    : np.zeros(N),
        'gt_pn' : np.array([]),
        'gt_pe' : np.array([]),
        'gt_pd' : np.array([]),
    }

    # ── Bucle principal de integración ────────────────────────────────────────
    for i in range(N):
        # Paso de tiempo
        dt = t[i] - t[i-1] if i > 0 else (t[1] - t[0] if N > 1 else 0.02)

        # ── Bloque 1: Cinemática de actitud ───────────────────────────────────
        # Construir la matriz H(φ, θ) (ver ecuación de cinemática de Euler)
        H = _calculate_H(phi, theta)

        # Tasas angulares medidas por el giroscopio [p, q, r]
        omega_body = np.array([p_rate[i], q_rate[i], r_rate[i]])

        # Tasas de cambio de los ángulos de Euler: [φ̇, θ̇, ψ̇] = H · [p, q, r]
        euler_rates = H @ omega_body

        # Integración de Euler hacia adelante
        phi   += euler_rates[0] * dt
        theta += euler_rates[1] * dt
        psi   += euler_rates[2] * dt

        # ── Bloque 2: DCM Body → NED ──────────────────────────────────────────
        # C_bn: transforma vectores de NED → Body
        # C_nb = C_bn^T: transforma vectores de Body → NED
        C_bn = _calculate_C_bn(phi, theta, psi)
        C_nb = C_bn.T   # Body → NED

        # ── Bloque 3: Navegación (aceleración en NED) ─────────────────────────
        # Rotar medición del acelerómetro al frame NED
        a_body = np.array([ax[i], ay[i], az[i]])
        a_ned  = C_nb @ a_body   # aceleración específica en NED

        # Compensar gravedad en NED.
        # El Tello reporta la fuerza específica en el frame Body con el eje Z
        # positivo hacia ABAJO del fuselaje (convención NED body).  En reposo
        # el acelerómetro mide az ≈ −g (reacción normal opuesta a la gravedad,
        # que en body-Z-down apunta hacia +Z → el sensor mide −g).
        # Al rotar al NED: a_ned[2] ≈ −g (Down).
        # La gravedad verdadera en NED es +g (Down), así que para obtener la
        # aceleración cinemática hay que SUMAR g (neutralizar el −g del sensor):
        #   a_cin_ned[2] = a_ned[2] + g  →  −g + g = 0 en reposo ✓
        a_ned[2] += GRAVITY

        # ── Bloque 4: Integrar velocidad ──────────────────────────────────────
        v_n += a_ned[0] * dt
        v_e += a_ned[1] * dt
        v_d += a_ned[2] * dt

        # ── Bloque 5: Integrar posición ───────────────────────────────────────
        p_n += v_n * dt
        p_e += v_e * dt
        p_d += v_d * dt

        # ── Guardar resultados en grados para la interfaz ─────────────────────
        res['phi'][i]   = np.degrees(phi)
        res['theta'][i] = np.degrees(theta)
        res['psi'][i]   = np.degrees(psi)
        res['vn'][i]    = v_n
        res['ve'][i]    = v_e
        res['vd'][i]    = v_d
        res['pn'][i]    = p_n
        res['pe'][i]    = p_e
        res['pd'][i]    = p_d

    # ── Cargar Ground Truth ───────────────────────────────────────────────────
    # El CSV del GT tiene columnas: time_s, gt_pos_x_m, gt_pos_y_m, gt_pos_z_m
    # Convención del GT: X=Norte, Y=Este, Z=Arriba (→ pd = -Z para NED)
    if gt_path is not None:
        try:
            gt = pd.read_csv(gt_path)
            res['gt_pn'] = gt['gt_pos_x_m'].values.astype(float)
            res['gt_pe'] = gt['gt_pos_y_m'].values.astype(float)
            # gt_pos_z_m está en Up, pd en NED está en Down → negamos
            res['gt_pd'] = -gt['gt_pos_z_m'].values.astype(float)
            res['gt_t']  = gt['time_s'].values.astype(float)
        except Exception as e:
            print(f"[run_ahrs] Advertencia: no se pudo leer ground truth: {e}")

    return res
