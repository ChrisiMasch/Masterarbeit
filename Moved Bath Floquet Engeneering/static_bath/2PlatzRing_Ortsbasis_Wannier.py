"""
gamma_ring.py
=============
Zwei-Platz-Ring (System) + ein Badteilchen im "umgekehrten" Potential V_B = -V_S.

Was das Skript berechnet
------------------------
  H_S  = -J (a1† a2 + h.c.)                         (System, ein Band)
  H_SB = (γ* a1† a2 + h.c.) b†b + U11 a1†a1 b†b + U22 a2†a2 b†b

mit
  J   = -∫ dr w1(r) h_S w2(r)                        (Tunnelamplitude)
  γ*  =  g ∫ d r w1*(r) w2(r) |φ_B(r)|²               (bad-assistiertes Tunneln)
  Uii =  g ∫ d r |wi(r)|²   |φ_B(r)|²                 (Dichte-Dichte-Kopplung)

Außerdem: Vergleich "feste Wannier-Funktionen" (J_eff = J - γ, erste Ordnung in g)
mit der "exakten" Rechnung, in der man das System im Potential V_S + g|φ_B|²
neu diagonalisiert (statisches Bad, n_B = 1).

Einheiten: ħ = 1, Systemmasse m = 1, Ringradius R = 1.
Energien also in Einheiten von ħ²/(m R²), Ort = Winkel θ ∈ [0, 2π).
"""
#%%
import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 0) PARAMETER  (hier kannst du drehen)
# ---------------------------------------------------------------------------
N_GRID = 300        # Anzahl Gitterpunkte auf dem Ring (Diskretisierung von θ)
V0     = 6.0         # Barrierenhöhe des Systempotentials
M_SYS  = 1.0         # Masse der Systemteilchen
M_BATH = 1.0         # Masse des Badteilchens
G      = 0.5         # Kopplungskonstante g (Kontaktwechselwirkung g·δ(θ-θ'))
G_SCAN = np.linspace(-4.0, 4.0, 81)   # g-Werte für den Vergleich exakt vs. 1. Ordnung

# ---------------------------------------------------------------------------
# 1) GITTER AUF DEM RING
# ---------------------------------------------------------------------------
x_werte  = np.linspace(0.0, 2.0 * np.pi, N_GRID, endpoint=False)  # periodisch: 2π ≡ 0
dr = x_werte[1] - x_werte[0]

def integrate(f):
    """∫ f(r) dr über den Ring (Riemann-Summe = exakt für periodische Gitter-Funktionen)."""
    return np.sum(f) * dr
# ---------------------------------------------------------------------------
# 2) POTENTIALE
# ---------------------------------------------------------------------------
# System: V_S(r) = V0 cos²r
#   -> Minima (= die zwei Plätze) bei r = π/2 (Platz 1) und r = 3π/2 (Platz 2)
#   -> Maxima (= die zwei Barrieren/Verbindungen) bei r = 0 und r = π
V_S = V0 * np.cos(x_werte) ** 2

# Bad: genau umgekehrt, V_B = -V_S
#   -> Täler des Bades liegen genau auf den Barrieren des Systems
#V_B = -V_S
V_B = V0 * np.cos(x_werte - np.pi/2) ** 2   
# ---------------------------------------------------------------------------
# 3) HAMILTON-MATRIX FÜR EIN TEILCHEN AUF DEM RING
# ---------------------------------------------------------------------------
def ring_hamiltonian(V, mass):
    """
    Einteilchen-Hamiltonian h = -1/(2 m) d²/dr² + V(r) als N×N-Matrix. wobei hbar=1
    Zweite Ableitung mit finiten Differenzen (3-Punkt-Formel),
    periodische Randbedingung: Punkt N-1 ist Nachbar von Punkt 0 (Ring!).
    """
    n = len(V)
    kin = 1.0 / (2.0 * mass * dr ** 2)          # Vorfaktor der kinetischen Energie
    H = np.diag(2.0 * kin + V)                      # Diagonale: -(-2)·kin + V
    off = -kin * np.ones(n - 1)
    H += np.diag(off, 1) + np.diag(off, -1)         # nächste Nachbarn
    H[0, -1] = H[-1, 0] = -kin                      # Ring schließen
    return H

def lowest_states(H, k):
    """Die k tiefsten Eigenwerte/-funktionen; Funktionen normiert auf ∫|φ|² dr = 1."""
    E, vecs = eigh(H, subset_by_index=[0, k - 1])
    phis = vecs / np.sqrt(dr)                   # Vektor-Norm 1  ->  Integral-Norm 1
    return E, phis

# ---------------------------------------------------------------------------
# 4) SYSTEM: φ+, φ-  ->  WANNIER-FUNKTIONEN w1, w2
# ---------------------------------------------------------------------------
H_S = ring_hamiltonian(V_S, M_SYS)
E_S, phi_S = lowest_states(H_S, 4)

phi_p = phi_S[:, 0].copy()    # φ+ : symmetrisch, Grundzustand
phi_m = phi_S[:, 1].copy()    # φ- : antisymmetrisch, 1. angeregter Zustand

# Vorzeichen festlegen (Eigenvektoren sind nur bis auf ±1 bestimmt):
#   φ+ überall positiv,  φ- positiv bei Platz 1 (θ = π/2)
if integrate(phi_p) < 0:
    phi_p *= -1
i_site1 = np.argmin(np.abs(x_werte - np.pi / 2))
#i_site2 = np.argmin(np.abs(x_werte - 3 * np.pi / 2))
if phi_m[i_site1] < 0:
    phi_m *= -1

# Wannier-Funktionen: w1 sitzt auf Platz 1, w2 auf Platz 2
w1 = (phi_p + phi_m) / np.sqrt(2)
w2 = (phi_p - phi_m) / np.sqrt(2)

# ---------------------------------------------------------------------------
# 5) SYSTEMPARAMETER: ε und J
# ---------------------------------------------------------------------------
def matrix_element(f, H, g_):
    """∫ f(r)) [h g](r) dr  — h als Matrix angewendet auf die Gitterwerte von g."""
    return integrate(f * (H @ g_))

J_integral = - matrix_element(w1, H_S, w2)    # J = -∫ w1 h w2
J_split    = (E_S[1] - E_S[0]) / 2           # J = (E- - E+)/2   (Kontrolle)
eps        = matrix_element(w1, H_S, w1)     # Platzenergie ε = ∫ w1 h w1

# ---------------------------------------------------------------------------
# 6) BAD: Grundzustand φ_B im Potential V_B 
# ---------------------------------------------------------------------------
H_B = ring_hamiltonian(V_B, M_BATH)
E_B, phi_B_all = lowest_states(H_B, 2)
phi_B = phi_B_all[:, 0]
rho_B = phi_B ** 2                            # Baddichte |φ_B(θ)|², ∫ρ_B dθ = 1

# ---------------------------------------------------------------------------
# 7) KOPPLUNGEN γ, U11, U22  (feste Wannier-Funktionen, erste Ordnung in g)
# ---------------------------------------------------------------------------
gamma     = G * integrate(w1 * w2 * rho_B)                   # γ (reell, da w reell)
gamma_pm  = G / 2 * integrate((phi_p**2 - phi_m**2) * rho_B) # γ über φ± (Kontrolle)
U11       = G * integrate(w1**2 * rho_B)
U22       = G * integrate(w2**2 * rho_B)

# ---------------------------------------------------------------------------
# 8) VERGLEICH: feste Wannier-Fkt. (J - γ)  vs.  exakt neu diagonalisiert
# ---------------------------------------------------------------------------
# "Exakt" = Badteilchen sitzt statisch in φ_B (n_B = 1)  ->  System spürt
# das Zusatzpotential g·|φ_B(θ)|². Neu diagonalisieren, Aufspaltung ablesen.
gamma_per_g = integrate(w1 * w2 * rho_B)     # γ/g  (γ ist linear in g)
J_first_order = J_integral - G_SCAN * gamma_per_g
J_exact = np.empty_like(G_SCAN)
for k, g_ in enumerate(G_SCAN):
    E_new, _ = lowest_states(H_S + np.diag(g_ * rho_B), 2)
    J_exact[k] = (E_new[1] - E_new[0]) / 2

# ---------------------------------------------------------------------------
# 9) AUSGABE
# ---------------------------------------------------------------------------
print("=== System (V_S = V0 cos²θ, V0 = %.1f) ===" % V0)
print("tiefste Energien E0..E3      :", np.round(E_S, 5))
print("J = -∫ w1 h w2               : %.6f" % J_integral)
print("J = (E- - E+)/2  (Kontrolle) : %.6f" % J_split)
print("ε = ∫ w1 h w1                : %.6f" % eps)
print("∫ w1 w2 dθ  (muss 0 sein)    : %.2e" % integrate(w1 * w2))
print()
print("=== Bad (V_B = -V_S) ===")
print("tiefste Energien E0, E1      :", np.round(E_B, 5))
print()
print("=== Kopplungen für g = %.2f ===" % G)
print("γ   = g ∫ w1 w2 |φ_B|²       : %.6f" % gamma)
print("γ   über φ± (Kontrolle)      : %.6f" % gamma_pm)
print("U11 = g ∫ |w1|² |φ_B|²       : %.6f" % U11)
print("U22 = g ∫ |w2|² |φ_B|²       : %.6f" % U22)
print("U11 - U22 (Verstimmung)      : %.2e" % (U11 - U22))
print("γ / J                        : %.4f" % (gamma / J_integral))
print()
print("=== J_eff: erste Ordnung vs. exakt ===")
for g_ in [-4, -2, -1, -0.5, 0.5, 1, 2, 4]:
    k = np.argmin(np.abs(G_SCAN - g_))
    print("g = %5.2f   J - γ = %.6f   exakt = %.6f   rel. Abw. = %6.2f %%"
          % (G_SCAN[k], J_first_order[k], J_exact[k],
             100 * (J_first_order[k] - J_exact[k]) / J_exact[k]))

# ---------------------------------------------------------------------------
# 10) PLOTS
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6b6b6b"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "font.size": 10})
x = x_werte / np.pi    # x-Achse in Einheiten von π
#%%
fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
ax = axs.ravel()

# (a) Potentiale
ax[0].plot(x, V_S, color=BLUE, lw=2, label="System $V_S = V_0\\cos^2\\theta$")
ax[0].plot(x, V_B, color=ORANGE, lw=2, label="Bad $V_B = -V_S$")
ax[0].plot(x, V_S + G * rho_B, color=BLUE, lw=1.5, ls="--",
           label="System + Bad: $V_S + g|\\varphi_B|^2$")
for xs, name in [(0.5, "Platz 1"), (1.5, "Platz 2")]:
    ax[0].axvline(xs, color=GRAY, lw=0.8, ls=":")
    ax[0].text(xs, V0 * 1.08, name, ha="center", color=GRAY)
ax[0].set(xlabel="θ / π", ylabel="Potential", title="(a) Potentiale auf dem Ring",
          ylim=(-1, V0 * 3))
ax[0].legend(loc="lower center", frameon=False, fontsize=9)

# (b) Dichten: Wannier-Funktionen und Baddichte
ax[1].plot(x, w1**2, color=BLUE, lw=2, label="$|w_1|^2$ (Platz 1)")
ax[1].plot(x, w2**2, color=AQUA, lw=2, label="$|w_2|^2$ (Platz 2)")
ax[1].plot(x, rho_B, color=ORANGE, lw=2, label="$|\\varphi_B|^2$ (Bad)")
ax[1].set(xlabel="θ / π", ylabel="Dichte  [1/rad]",
          title="(b) Wannier-Funktionen und Baddichte")
ax[1].legend(frameon=False, fontsize=9, loc="upper center")

# (c) Woher γ kommt: das Produkt w1·w2 (integriert zu 0) und der Integrand
#     w1·w2·|φ_B|² (Fläche darunter = γ/g). Beide auf ihr Maximum normiert,
#     damit sie auf eine Achse passen (unterschiedliche Einheiten!).
prod      = w1 * w2
integrand = w1 * w2 * rho_B
ax[2].plot(x, prod / np.max(np.abs(prod)), color=YELLOW, lw=2,
           label="$w_1 w_2$   (∫ = 0)")
ax[2].fill_between(x, integrand / np.max(np.abs(integrand)), color=ORANGE, alpha=0.35,
                   lw=0)
ax[2].plot(x, integrand / np.max(np.abs(integrand)), color=ORANGE, lw=2,
           label="$w_1 w_2 |\\varphi_B|^2$   (∫ = γ/g > 0)")
ax[2].axhline(0, color=GRAY, lw=0.8)
ax[2].set(xlabel="θ / π", ylabel="normiert auf Maximum",
          title="(c) Woher γ kommt: Bad gewichtet die Barrieren")
ax[2].legend(frameon=False, fontsize=9, loc="lower center")

# (d) J_eff vs g
ax[3].plot(G_SCAN, J_exact, color=BLUE, lw=2, label="exakt (neu diagonalisiert)")
ax[3].plot(G_SCAN, J_first_order, color=ORANGE, lw=2, ls="--",
           label="feste Wannier-Fkt.: $J-\\gamma$")
ax[3].axvline(G, color=GRAY, lw=0.8, ls="--")
ax[3].plot(G, J_integral - gamma, "o", color=ORANGE)
ax[3].axhline(J_integral, color=GRAY, lw=0.8, ls=":")
ax[3].text(G_SCAN[0], J_integral, " J (ohne Bad)", va="bottom", color=GRAY, fontsize=9)
ax[3].set(xlabel="Kopplung g  (g > 0: repulsiv & g<0: attraktiv)", ylabel="effektives Tunneln $J_{eff}$",
          title="(d) Effektives Tunneln mit einem Badteilchen")
ax[3].legend(frameon=False, fontsize=9)



fig.tight_layout()
fig.savefig("gamma_ring.png", dpi=150)
print("\nPlot gespeichert: gamma_ring.png")
# %%
"""
gamma_scan.py
=============
Wie hängt γ davon ab, WO das Badteilchen sitzt und WIE STARK es koppelt?

Badteilchen: in einem Kasten (unendlich hohe Wände) der Breite b, zentriert bei x_B.
Grundzustand im Kasten (analytisch, keine Diagonalisierung nötig):
    φ_B(x) = √(2/b) · cos(π (x − x_B) / b)    für |x − x_B| < b/2,   sonst 0

Damit (feste Wannier-Funktionen w1, w2 aus V_S, wie in gamma_ring.py):
    γ(x_B)   = g ∫ w1 w2 |φ_B|² dx
    U11 − U22 = g ∫ (|w1|² − |w2|²) |φ_B|² dx        (Verstimmung der Plätze)

Grenzfall sehr schmaler Kasten (|φ_B|² → δ(x − x_B)):
    γ(x_B) → g · w1(x_B) · w2(x_B)
Der Kasten tastet also das Produkt w1·w2 an der Stelle x_B ab, mit Breite b "verschmiert".

Einheiten wie gehabt: ħ = m = R = 1, Ort x = θ ∈ [0, 2π).
"""

# ---------------------------------------------------------------------------
# 0) PARAMETER
# ---------------------------------------------------------------------------
BOX_WIDTHS = [0.3, 0.8, 1.5]                   # Kastenbreiten b (in rad), die verglichen werden
X_B_SCAN = np.linspace(0, 2 * np.pi, 361)      # Positionen des Kastenzentrums


# ---------------------------------------------------------------------------
# 2) BADDICHTE IM KASTEN
# ---------------------------------------------------------------------------
def rho_box(x_B, b):
    """
    |φ_B(x)|² für ein Teilchen im Kasten der Breite b um x_B.
    Abstand periodisch gemessen (Ring!), damit ein Kasten über x = 0 hinweg funktioniert.
    """
    d = (x - x_B + np.pi) % (2 * np.pi) - np.pi          # periodischer Abstand in [−π, π)
    rho = np.where(np.abs(d) < b / 2, (2 / b) * np.cos(np.pi * d / b) ** 2, 0.0)
    return rho / integrate(rho)                           # numerisch exakt normieren

# ---------------------------------------------------------------------------
# 3) SCAN ÜBER DIE POSITION x_B  (pro Einheit g, da alles linear in g ist)
# ---------------------------------------------------------------------------
gamma_per_g  = {}     # γ/g        als Funktion von x_B, für jede Breite b
detune_per_g = {}     # (U11−U22)/g
for b in BOX_WIDTHS:
    gamma_per_g[b]  = np.array([integrate(w1 * w2 * rho_box(xb, b)) for xb in X_B_SCAN])
    detune_per_g[b] = np.array([integrate((w1**2 - w2**2) * rho_box(xb, b)) for xb in X_B_SCAN])

# Grenzfall δ-förmiges Bad: einfach die Funktionen an der Stelle x_B
delta_gamma  = np.interp(X_B_SCAN, np.append(x, 2*np.pi), np.append(w1 * w2, (w1 * w2)[0]))
delta_detune = np.interp(X_B_SCAN, np.append(x, 2*np.pi),
                         np.append(w1**2 - w2**2, (w1**2 - w2**2)[0]))

# ---------------------------------------------------------------------------
# 4) AUSGABE: ein paar markante Positionen
# ---------------------------------------------------------------------------
b_ref = BOX_WIDTHS[1]
print("J (ohne Bad) = %.6f\n" % J)
print("Kastenbreite b = %.1f, Werte pro Einheit g:" % b_ref)
print("%-28s %12s %12s %10s" % ("Position", "γ/g", "(U11−U22)/g", "γ/(gJ)"))
for name, xb in [("Barriere (x = 0)", 0.0),
                 ("zwischen Barriere u. Platz 1", np.pi / 4),
                 ("Platz 1 (x = π/2)", np.pi / 2),
                 ("Barriere (x = π)", np.pi),
                 ("Platz 2 (x = 3π/2)", 3 * np.pi / 2)]:
    gg = integrate(w1 * w2 * rho_box(xb, b_ref))
    dd = integrate((w1**2 - w2**2) * rho_box(xb, b_ref))
    print("%-28s %12.6f %12.6f %10.4f" % (name, gg, dd, gg / J))

# ---------------------------------------------------------------------------
# 5) PLOTS
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, GRAY, DARK = "#257de0", "#f47230", "#00b894", "#6b6b6b", "#1b64be"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "font.size": 10})
cols = [BLUE, AQUA, ORANGE]
xs = X_B_SCAN / np.pi

def mark_sites(axis):
    """Plätze und Barrieren als dünne Hilfslinien mit Beschriftung."""
    for xv, name in [(0, "Barriere"), (0.5, "Platz 1"), (1, "Barriere"),
                     (1.5, "Platz 2"), (2, "Barriere")]:
        axis.axvline(xv, color=GRAY, lw=0.7, ls=":")
        axis.text(xv, 1.0, name, transform=axis.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=8, color=GRAY)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

# (a) γ/g vs Position
for b, c in zip(BOX_WIDTHS, cols):
    ax[0].plot(xs, gamma_per_g[b], color=c, lw=2, label="Kastenbreite b = %.1f" % b)
ax[0].plot(xs, delta_gamma, color=GRAY, lw=1.2, ls="--", label="δ-Bad: $w_1(x_B)\\,w_2(x_B)$")
ax[0].axhline(0, color=GRAY, lw=0.8)
mark_sites(ax[0])
ax[0].set(xlabel="Position des Badteilchens  $x_B / \\pi$", ylabel="γ / g",
          title="(a) γ hängt davon ab, wo das Bad sitzt")
ax[0].legend(frameon=False, fontsize=8.5, loc="lower center")

# (b) Verstimmung (U11−U22)/g vs Position
for b, c in zip(BOX_WIDTHS, cols):
    ax[1].plot(xs, detune_per_g[b], color=c, lw=2, label="b = %.1f" % b)
ax[1].plot(xs, delta_detune, color=GRAY, lw=1.2, ls="--", label="δ-Bad")
ax[1].axhline(0, color=GRAY, lw=0.8)
mark_sites(ax[1])
ax[1].set(xlabel="Position des Badteilchens  $x_B / \\pi$", ylabel="$(U_{11}-U_{22})$ / g",
          title="(b) Verstimmung zwischen den Plätzen")
ax[1].legend(frameon=False, fontsize=8.5, loc="lower left")

# (c) γ vs g für drei Positionen (b = b_ref): immer eine Gerade, Steigung = γ/g
for name, xb, c in [("Bad auf Barriere", 0.0, BLUE),
                    ("Bad bei x = π/4", np.pi / 4, AQUA),
                    ("Bad auf Platz 1", np.pi / 2, ORANGE)]:
    slope = integrate(w1 * w2 * rho_box(xb, b_ref))
    ax[2].plot(G_SCAN, G_SCAN * slope, color=c, lw=2, label=name)
ax[2].axhline(0, color=GRAY, lw=0.8)
ax[2].set(xlabel="Kopplung g  (g > 0: repulsiv)", ylabel="γ",
          title="(c) γ vs. g  (b = %.1f): linear, Steigung je nach Ort" % b_ref)
ax[2].legend(frameon=False, fontsize=9)

for a_ in ax:
    a_.set_title(a_.get_title(), pad=18)   # Platz für die Platz-/Barrieren-Beschriftung
fig.tight_layout()
fig.savefig("gamma_scan.png", dpi=150)
print("\nPlot gespeichert: gamma_scan.png")
# %%
