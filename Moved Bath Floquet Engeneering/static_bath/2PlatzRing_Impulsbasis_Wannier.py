"""
gamma_ring_kspace.py
====================
Dasselbe Problem wie gamma_ring.py (Zwei-Platz-Ring + ein Badteilchen),
aber in der IMPULSBASIS gerechnet:

  Bloch-Ansatz:   ψ_nk(x) = e^{i k π x / a} · u_nk(x)
                  u_nk(x + a) = u_nk(x)          (gitterperiodisch)

  u_nk als Fourierreihe:   u_nk(x) = Σ_G c_nk(G) e^{iGx},   G = 2π j / a

  Für jedes k ein kleines Eigenwertproblem:
     H_k[G, G'] = (kπ/a + G)² / 2m · δ_GG'  +  V_{G−G'}
  mit den Fourierkomponenten V_G des Potentials.

  Wannier-Funktion auf Platz j (Zentrum R_j):
     w_j(x) = 1/√N Σ_k e^{−i k π R_j / a} ψ_k(x)

Danach wie gehabt:
  J   = (E(k=1) − E(k=0)) / 2       (= −∫ w1* h w2)
  γ*  = g ∫ w1* w2 |φ_B|² dx
  Uii = g ∫ |wi|² |φ_B|² dx

Einheiten: ħ = 1, m = 1. Gitterkonstante a = π, also Ringlänge L = N_SITES·a = 2π
(entspricht Ringradius R = 1, x = θ). k wird in Einheiten von π/a angegeben.
"""
#%%
import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 0) PARAMETER
# ---------------------------------------------------------------------------
A_LAT   = np.pi       # Gitterkonstante a (Abstand zweier Plätze)
N_SITES = 2           # Anzahl Plätze auf dem Ring  ->  Ringlänge L = N_SITES · a
V0      = 6.0         # Barrierenhöhe des Systempotentials
M_SYS   = 1.0         # Masse Systemteilchen
M_BATH  = 1.0         # Masse Badteilchen
G       = 0.5         # Kopplungskonstante g (g > 0 repulsiv, g < 0 attraktiv)
G_SCAN  = np.linspace(-4.0, 4.0, 81)

J_MAX   = 15          # ebene Wellen: G = 2π j / a  mit  j = −J_MAX ... +J_MAX
M_CELL  = 256         # Ortsgitterpunkte pro Einheitszelle (nur fürs Auswerten/Integrieren)

L_RING  = N_SITES * A_LAT

# ---------------------------------------------------------------------------
# 1) ORTSGITTER (nur zum Auswerten der Funktionen und für Integrale)
# ---------------------------------------------------------------------------
x_cell = np.arange(M_CELL) * A_LAT / M_CELL                       # eine Zelle [0, a)
x      = np.arange(N_SITES * M_CELL) * A_LAT / M_CELL             # ganzer Ring [0, L)
dx     = x[1] - x[0]

def integrate(f):
    """∫_0^L f(x) dx  (Riemann-Summe; für glatte periodische Funktionen sehr genau)."""
    return np.sum(f) * dx

# ---------------------------------------------------------------------------
# 2) POTENTIALE  (beide gitterperiodisch mit Periode a)
# ---------------------------------------------------------------------------
# System: Minima (Plätze) bei x = a/2, 3a/2 ; Maxima (Barrieren) bei x = 0, a
def V_S_func(xx):
    return V0 * np.cos(np.pi * xx / A_LAT) ** 2

# Bad: "umgekehrt" -> Täler genau auf den Systembarrieren
def V_B_func(xx):
    return V0 * np.sin(np.pi * xx / A_LAT) ** 2

# Zentren der Plätze (Wannier-Zentren)
R_sites = A_LAT / 2 + A_LAT * np.arange(N_SITES)     # [π/2, 3π/2]

# ---------------------------------------------------------------------------
# 3) IMPULSBASIS: reziproke Gittervektoren G und Fourierkomponenten V_G
# ---------------------------------------------------------------------------
j_list = np.arange(-J_MAX, J_MAX + 1)          # Index der ebenen Wellen
G_list = 2 * np.pi * j_list / A_LAT            # G = 2π j / a  (hier: G = 2j)

def fourier_coeffs(V_cell):
    """
    Fourierkomponenten V_G = (1/a) ∫_0^a V(x) e^{−iGx} dx eines a-periodischen
    Potentials, aus den Werten auf EINER Einheitszelle (per FFT).
    Rückgabe: Funktion  dj -> V_{G(dj)}  für Differenzen dj = j − j'.
    """
    Vg = np.fft.fft(V_cell) / len(V_cell)      # Vg[m] = V_{G = 2π m / a}
    def V_of(dj):
        return Vg[dj % len(V_cell)]            # negative dj -> von hinten
    return V_of

# ---------------------------------------------------------------------------
# 4) H_k AUFSTELLEN UND DIAGONALISIEREN
# ---------------------------------------------------------------------------
def build_Hk(k, V_of, mass):
    """
    H_k[j, j'] = (kπ/a + G_j)² / 2m · δ_jj'  +  V_{G_j − G_j'}
      Diagonale : kinetische Energie der ebenen Welle e^{i(kπ/a + G)x}
      Nebendiag.: Potential koppelt G an G' (hier nur |G − G'| = 2π/a, weil cos²)
    """
    kq = k * np.pi / A_LAT                      # k in physikalischen Einheiten
    dj = j_list[:, None] - j_list[None, :]      # Matrix aller Differenzen j − j'
    H = V_of(dj).astype(complex)                # Potentialteil V_{G−G'}
    H += np.diag((kq + G_list) ** 2 / (2 * mass))   # kinetischer Teil
    return H

def solve_k(k, V_of, mass, n_bands=3):
    """Tiefste n_bands Eigenwerte E_n(k) und Fourierkoeffizienten c_nk(G) (Spalten)."""
    E, c = eigh(build_Hk(k, V_of, mass), subset_by_index=[0, n_bands - 1])
    return E, c

def u_on_grid(c):
    """u_k(x) = Σ_G c(G) e^{iGx}  auf dem Ortsgitter des ganzen Rings."""
    return np.exp(1j * np.outer(x, G_list)) @ c

def psi_on_grid(k, c):
    """Bloch-Funktion ψ_k(x) = e^{ikπx/a} u_k(x) / √L  ->  normiert auf ∫_0^L |ψ|² = 1."""
    return np.exp(1j * k * np.pi * x / A_LAT) * u_on_grid(c) / np.sqrt(L_RING)

# Erlaubte k-Werte auf dem Ring mit N_SITES Plätzen (periodisch: ψ(x+L) = ψ(x)):
#   k = 2m / N_SITES  (in Einheiten von π/a), in die 1. Brillouin-Zone (−1, 1] geschoben
k_allowed = np.array([2 * m / N_SITES for m in range(N_SITES)])
k_allowed[k_allowed > 1] -= 2                   # N_SITES = 2  ->  k ∈ {0, 1}  (k = 1 ≡ −1: Zonenrand)

V_S_of = fourier_coeffs(V_S_func(x_cell))
V_B_of = fourier_coeffs(V_B_func(x_cell))

# ---------------------------------------------------------------------------
# 5) SYSTEM: Bloch-Zustände des untersten Bandes -> Wannier-Funktionen
# ---------------------------------------------------------------------------
E_k   = {}      # E_0(k) des untersten Bandes
psi_k = {}      # ψ_0k(x) auf dem Gitter, mit fester Phase (Eichung)
for k in k_allowed:
    E, c = solve_k(k, V_S_of, M_SYS)
    c0 = c[:, 0]                                 # unterstes Band n = 0

    # EICHUNG (Phase festlegen, Verallgemeinerung der Vorzeichen-Regel):
    #   ψ_k ist nur bis auf einen Faktor e^{iα} bestimmt. Wir wählen α so,
    #   dass u_k(R_1) = Σ_G c(G) e^{iG R_1} reell und positiv ist.
    #   Dann addieren sich alle k-Beiträge bei Platz 1 konstruktiv.
    u_at_R1 = np.sum(c0 * np.exp(1j * G_list * R_sites[0]))
    c0 = c0 * np.conj(u_at_R1) / np.abs(u_at_R1)

    E_k[k]   = E[0]
    psi_k[k] = psi_on_grid(k, c0)

# Wannier-Funktionen:  w_j(x) = 1/√N Σ_k e^{−ikπR_j/a} ψ_k(x)
def wannier(j):
    return sum(np.exp(-1j * k * np.pi * R_sites[j] / A_LAT) * psi_k[k]
               for k in k_allowed) / np.sqrt(N_SITES)

w1, w2 = wannier(0), wannier(1)

# ---------------------------------------------------------------------------
# 6) TUNNELN J AUS DER BANDSTRUKTUR
# ---------------------------------------------------------------------------
# Allgemein:  ⟨w_1|h|w_2⟩ = 1/N Σ_k e^{ikπ(R_1 − R_2)/a} E(k)   ("Hopping = FT der Dispersion")
hop_12 = sum(np.exp(1j * k * np.pi * (R_sites[0] - R_sites[1]) / A_LAT) * E_k[k]
             for k in k_allowed) / N_SITES
J_fourier = -hop_12.real
J_split   = (max(E_k.values()) - min(E_k.values())) / 2      # für N = 2: (E(1) − E(0))/2
eps       = np.mean(list(E_k.values()))                       # Platzenergie = Bandmitte

# ---------------------------------------------------------------------------
# 7) BAD: Grundzustand = unterstes Band bei k = 0
# ---------------------------------------------------------------------------
E_B, c_B = solve_k(0.0, V_B_of, M_BATH)
phi_B = psi_on_grid(0.0, c_B[:, 0])
rho_B = np.abs(phi_B) ** 2                     # Baddichte, ∫_0^L ρ_B dx = 1

# ---------------------------------------------------------------------------
# 8) KOPPLUNGEN γ, U11, U22
# ---------------------------------------------------------------------------
gamma_per_g = integrate(np.conj(w1) * w2 * rho_B)      # γ*/g  (komplex erlaubt)
gamma = G * gamma_per_g
U11   = G * integrate(np.abs(w1) ** 2 * rho_B).real
U22   = G * integrate(np.abs(w2) ** 2 * rho_B).real

# ---------------------------------------------------------------------------
# 9) VERGLEICH: J − γ  vs.  exakt (H_k mit V_S + g ρ_B neu diagonalisieren)
# ---------------------------------------------------------------------------
# ρ_B hat ebenfalls Periode a -> das Problem bleibt k-diagonal, nur V_G ändert sich.
rho_B_cell = rho_B[:M_CELL].real
J_first_order = J_fourier - G_SCAN * gamma_per_g.real
J_exact = np.empty_like(G_SCAN)
for i, g_ in enumerate(G_SCAN):
    V_new_of = fourier_coeffs(V_S_func(x_cell) + g_ * rho_B_cell)
    E_new = [solve_k(k, V_new_of, M_SYS)[0][0] for k in k_allowed]
    J_exact[i] = (max(E_new) - min(E_new)) / 2

# ---------------------------------------------------------------------------
# 10) AUSGABE
# ---------------------------------------------------------------------------
print("=== Impulsbasis: %d ebene Wellen pro k ===" % len(G_list))
print("erlaubte k (Einheiten π/a)   :", k_allowed)
for k in k_allowed:
    print("  E_0(k = %+.0f)              : %.6f" % (k, E_k[k]))
print("J = −Re⟨w1|h|w2⟩ (Fourier)   : %.6f" % J_fourier)
print("J = (E_max − E_min)/2        : %.6f" % J_split)
print("ε (Bandmitte)                : %.6f" % eps)
print("∫|w1|² dx  (muss 1 sein)     : %.6f" % integrate(np.abs(w1) ** 2))
print("|∫ w1* w2 dx| (muss 0 sein)  : %.2e" % abs(integrate(np.conj(w1) * w2)))
print("max |Im w1| (reell?)         : %.2e" % np.max(np.abs(w1.imag)))
print()
print("=== Kopplungen für g = %.2f ===" % G)
print("γ   = g ∫ w1* w2 |φ_B|²      : %.6f  (Im: %.1e)" % (gamma.real, gamma.imag))
print("U11 = g ∫ |w1|² |φ_B|²       : %.6f" % U11)
print("U22 = g ∫ |w2|² |φ_B|²       : %.6f" % U22)
print("γ / J                        : %.4f" % (gamma.real / J_fourier))
print()
print("=== J_eff: erste Ordnung vs. exakt ===")
for g_ in [-4, -2, -1, 1, 2, 4]:
    i = np.argmin(np.abs(G_SCAN - g_))
    print("g = %5.2f   J − γ = %.6f   exakt = %.6f" % (G_SCAN[i], J_first_order[i], J_exact[i]))

# ---------------------------------------------------------------------------
# 11) PLOTS
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#6b6b6b"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

# (a) Bandstruktur E_n(k) einer UNENDLICHEN Kette, plus die auf dem Ring erlaubten k
k_cont = np.linspace(-1, 1, 201)
bands = np.array([solve_k(k, V_S_of, M_SYS)[0] for k in k_cont])
for n, col in zip(range(3), [BLUE, AQUA, GRAY]):
    ax[0].plot(k_cont, bands[:, n], color=col, lw=2, label="Band n = %d" % n)
for k in k_allowed:
    for kk in ([k, -k] if abs(k) == 1 else [k]):           # k = ±1 ist derselbe Punkt
        ax[0].plot(kk, E_k[k], "o", color=ORANGE, ms=8, zorder=5)
ax[0].plot([], [], "o", color=ORANGE, label="erlaubt auf 2-Platz-Ring")
ax[0].set(xlabel="k  [π/a]", ylabel="E_n(k)", title="(a) Bandstruktur aus H_k")
ax[0].legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.5, 0.3))

# (b) Wannier-Dichten und Baddichte
ax[1].plot(x / np.pi, np.abs(w1) ** 2, color=BLUE, lw=2, label="$|w_1|^2$ (Platz 1)")
ax[1].plot(x / np.pi, np.abs(w2) ** 2, color=AQUA, lw=2, label="$|w_2|^2$ (Platz 2)")
ax[1].plot(x / np.pi, rho_B, color=ORANGE, lw=2, label="$|\\varphi_B|^2$ (Bad)")
ax[1].set(xlabel="x / π", ylabel="Dichte", title="(b) Wannier-Fkt. aus Fourier-Summe über k")
ax[1].legend(frameon=False, fontsize=9, loc="upper center")

# (c) J_eff vs g
ax[2].plot(G_SCAN, J_exact, color=BLUE, lw=2, label="exakt (H_k neu diagonalisiert)")
ax[2].plot(G_SCAN, J_first_order, color=ORANGE, lw=2, ls="--", label="feste Wannier-Fkt.: $J-\\gamma$")
ax[2].axhline(J_fourier, color=GRAY, lw=0.8, ls=":")
ax[2].text(G_SCAN[0], J_fourier, " J (ohne Bad)", va="bottom", color=GRAY, fontsize=9)
ax[2].set(xlabel="Kopplung g  (g > 0: repulsiv)", ylabel="$J_{eff}$",
          title="(c) Effektives Tunneln")
ax[2].legend(frameon=False, fontsize=9)

fig.tight_layout()
fig.savefig("gamma_ring_kspace.png", dpi=150)
print("\nPlot gespeichert: gamma_ring_kspace.png")
#%%
# ===========================================================================
# ===========================================================================
#  ZUSATZ: γ-SCAN IN DER IMPULSBASIS
#  -> einfach ans Ende von gamma_ring_kspace.py anhängen
#
#  Frage: Wie hängt γ davon ab, WO das Badteilchen sitzt (und wie breit es ist)?
#
#  Badteilchen jetzt in einem Kasten der Breite b um x_B (statt im periodischen sin²).
#  Der Kasten ist NICHT gitterperiodisch -> kein Bloch-Theorem fürs Bad.
#  Basis fürs Bad sind daher die ebenen Wellen des ganzen Rings:
#       e^{i q_l x} / √L ,   q_l = 2π l / L ,   l ganzzahlig
#  (Das System bleibt wie oben: Bloch-Zustände aus H_k -> Wannier-Funktionen.)
#
#  Alles läuft über Fourierkoeffizienten, KEIN Ortsintegral:
#     w_j(x)   = Σ_l A_j(l) e^{iq_l x}/√L          (Wannier-Koeffizienten)
#     φ_B(x)   = Σ_l B(l)   e^{iq_l x}/√L          (Bad-Koeffizienten)
#     ∫ w1* w2 |φ_B|² dx = (1/L) Σ_q F12(q) R(−q)
#        F12(q) = Σ_l A1*(l) A2(l+q)     (Fourierkoeff. von w1* w2, mal L)
#        R(q)   = Σ_l B*(l)  B(l+q)      (Fourierkoeff. von |φ_B|², mal L)
#
#  Kasten verschieben um x_B  =  Phase im Impulsraum:  B(l) -> e^{−i q_l x_B} B(l)
#  -> man muss das Bad nur EINMAL pro Breite b diagonalisieren.
# ===========================================================================
# ===========================================================================

# ---------------------------------------------------------------------------
# 12) PARAMETER FÜR DEN SCAN
# ---------------------------------------------------------------------------
L_MAX      = 100                       # ebene Wellen des Rings: l = −L_MAX ... +L_MAX
V_WALL     = 200.0                     # Wandhöhe des Kastens (endlich, sonst konvergiert
                                       # die Impulsbasis nicht; 200 >> Energie im Kasten)
BOX_WIDTHS = [0.3, 0.8, 1.5]           # Kastenbreiten b
X_B_SCAN   = np.linspace(0, L_RING, 361)   # Positionen des Kastenzentrums
B_REF      = 0.8                       # Breite für Tabelle und Panel (c)

l_list = np.arange(-L_MAX, L_MAX + 1)  # Index l der ebenen Wellen des Rings
q_l    = 2 * np.pi * l_list / L_RING   # Wellenzahlen q_l  (hier: q_l = l, da L = 2π)

def idx(l):
    """Array-Index zur ganzen Zahl l."""
    return l + L_MAX

# ---------------------------------------------------------------------------
# 13) WANNIER-FUNKTIONEN ALS KOEFFIZIENTEN A_j(l)
# ---------------------------------------------------------------------------
# Bloch-Zustand ψ_k = e^{ikπx/a} Σ_G c(G) e^{iGx} / √L hat die Wellenzahlen kπ/a + G.
# Auf dem Ring ist das q_l mit  l = (kπ/a + G) · L / 2π   (ganzzahlig!).
# Dieselbe Rechnung und dieselbe Eichung wie in Abschnitt 5, nur behalten wir
# die Koeffizienten statt der Gitterwerte.
A1 = np.zeros(len(l_list), dtype=complex)
A2 = np.zeros(len(l_list), dtype=complex)
for k in k_allowed:
    E, c = solve_k(k, V_S_of, M_SYS)
    c0 = c[:, 0]
    u_at_R1 = np.sum(c0 * np.exp(1j * G_list * R_sites[0]))       # Eichung wie oben
    c0 = c0 * np.conj(u_at_R1) / np.abs(u_at_R1)
    l_of_G = np.rint((k * np.pi / A_LAT + G_list) * L_RING / (2 * np.pi)).astype(int)
    for jj, (lG, cG) in enumerate(zip(l_of_G, c0)):
        # w_j = 1/√N Σ_k e^{−ikπR_j/a} ψ_k
        A1[idx(lG)] += np.exp(-1j * k * np.pi * R_sites[0] / A_LAT) * cG / np.sqrt(N_SITES)
        A2[idx(lG)] += np.exp(-1j * k * np.pi * R_sites[1] / A_LAT) * cG / np.sqrt(N_SITES)

# Fourierkoeffizienten der Produkte (np.correlate(a, v)[q] = Σ_l a(l+q) v*(l))
F12 = np.correlate(A2, A1, mode="full")          # w1* w2
F11 = np.correlate(A1, A1, mode="full")          # |w1|²
F22 = np.correlate(A2, A2, mode="full")          # |w2|²
q_conv = 2 * np.pi * np.arange(-(len(l_list) - 1), len(l_list)) / L_RING  # zugehörige q

def overlap(Fq, Rq):
    """∫ (Produkt) · ρ_B dx = (1/L) Σ_q F(q) R(−q)   — rein im Impulsraum."""
    return np.sum(Fq * Rq[::-1]) / L_RING

# ---------------------------------------------------------------------------
# 14) BAD IM KASTEN: H_B in der Ring-Impulsbasis, Kasten zentriert bei x = 0
# ---------------------------------------------------------------------------
def box_ground_state(b):
    """
    Kasten: V = 0 für |x| < b/2, sonst V_WALL (periodisch auf dem Ring).
    Fourierkomponenten:  V(q) = V_WALL · [ δ_q0 − (b/L) · sinc(q b/2) ]
    H_B[l, l'] = q_l² / 2m_B · δ_ll'  +  V(q_l − q_l')
    Rückgabe: Koeffizienten B(l) des Grundzustands, Σ|B|² = 1.
    """
    dq = q_l[:, None] - q_l[None, :]
    Vq = -V_WALL * (b / L_RING) * np.sinc(dq * b / 2 / np.pi)      # np.sinc(z) = sin(πz)/(πz)
    Vq += V_WALL * np.eye(len(l_list))                               # δ_q0-Anteil
    H = Vq + np.diag(q_l ** 2 / (2 * M_BATH))
    E, v = eigh(H, subset_by_index=[0, 0])
    return v[:, 0]

R0 = {b: np.correlate(box_ground_state(b), box_ground_state(b), mode="full")
      for b in BOX_WIDTHS}                    # R(q) für Kasten bei x_B = 0

def R_at(b, x_B):
    """Kasten nach x_B verschieben = Phase e^{−iq x_B} auf R(q)."""
    return R0[b] * np.exp(-1j * q_conv * x_B)

# ---------------------------------------------------------------------------
# 15) SCAN ÜBER DIE POSITION
# ---------------------------------------------------------------------------
gamma_scan  = {b: np.array([overlap(F12, R_at(b, xb)).real for xb in X_B_SCAN])
               for b in BOX_WIDTHS}                       # γ/g
detune_scan = {b: np.array([overlap(F11 - F22, R_at(b, xb)).real for xb in X_B_SCAN])
               for b in BOX_WIDTHS}                       # (U11 − U22)/g
# δ-förmiges Bad: R(q) = 1  ->  liefert w1*(x_B) w2(x_B)
R_delta = np.ones_like(q_conv, dtype=complex)
gamma_delta = np.array([overlap(F12, R_delta * np.exp(-1j * q_conv * xb)).real
                        for xb in X_B_SCAN])

# ---------------------------------------------------------------------------
# 16) KONTROLLEN
# ---------------------------------------------------------------------------
# (i) Periodisches sin²-Bad aus Abschnitt 7 in derselben Koeffizienten-Sprache
B_per = np.zeros(len(l_list), dtype=complex)
l_of_G0 = np.rint(G_list * L_RING / (2 * np.pi)).astype(int)      # k = 0
B_per[idx(l_of_G0)] = c_B[:, 0]
gamma_per_k = overlap(F12, np.correlate(B_per, B_per, mode="full")).real
# (ii) Ein Kastenpunkt zusätzlich mit Ortsintegral nachgerechnet
B_test = box_ground_state(B_REF) * np.exp(-1j * q_l * (np.pi / 4))
phi_test = np.exp(1j * np.outer(x, q_l)) @ B_test / np.sqrt(L_RING)
gamma_grid_test = integrate(np.conj(w1) * w2 * np.abs(phi_test) ** 2).real
gamma_k_test    = overlap(F12, R_at(B_REF, np.pi / 4)).real

print("\n=== γ-Scan in der Impulsbasis (%d ebene Wellen) ===" % len(l_list))
print("Kontrolle sin²-Bad: γ/g Impulsraum = %.6f, Ortsintegral (Abschn. 8) = %.6f"
      % (gamma_per_k, gamma_per_g.real))
print("Kontrolle Kasten bei π/4: γ/g Impulsraum = %.6f, Ortsintegral = %.6f"
      % (gamma_k_test, gamma_grid_test))
print("\nKastenbreite b = %.1f, Kopplung g = %.2f:" % (B_REF, G))
print("%-30s %10s %12s %12s %9s" % ("Position", "γ/g", "γ", "U11−U22", "γ/J"))
for name, xb in [("Barriere (x = 0)", 0.0),
                 ("zw. Barriere u. Platz 1", np.pi / 4),
                 ("Platz 1 (x = π/2)", np.pi / 2),
                 ("Barriere (x = π)", np.pi),
                 ("Platz 2 (x = 3π/2)", 3 * np.pi / 2)]:
    gpg = overlap(F12, R_at(B_REF, xb)).real
    dpg = overlap(F11 - F22, R_at(B_REF, xb)).real
    print("%-30s %10.6f %12.6f %12.6f %9.4f" % (name, gpg, G * gpg, G * dpg, G * gpg / J_fourier))

# ---------------------------------------------------------------------------
# 17) PLOTS
# ---------------------------------------------------------------------------
cols = [BLUE, AQUA, ORANGE]
xs = X_B_SCAN / np.pi

def mark_sites(axis):
    for xv, name in [(0, "Barriere"), (0.5, "Platz 1"), (1, "Barriere"),
                     (1.5, "Platz 2"), (2, "Barriere")]:
        axis.axvline(xv, color=GRAY, lw=0.7, ls=":")
        axis.text(xv, 1.0, name, transform=axis.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=8, color=GRAY)

fig2, ax2 = plt.subplots(1, 3, figsize=(16, 4.6))

# (a) γ/g vs Position
for b, c in zip(BOX_WIDTHS, cols):
    ax2[0].plot(xs, gamma_scan[b], color=c, lw=2, label="Kastenbreite b = %.1f" % b)
ax2[0].plot(xs, gamma_delta, color=GRAY, lw=1.2, ls="--", label="δ-Bad: $w_1(x_B)\\,w_2(x_B)$")
ax2[0].axhline(gamma_per_k, color=GRAY, lw=1, ls="-.")
ax2[0].text(1.0, gamma_per_k, "periodisches sin²-Bad", ha="center", va="top", fontsize=8, color=GRAY)
ax2[0].axhline(0, color=GRAY, lw=0.8)
mark_sites(ax2[0])
ax2[0].set_xlabel("Position des Badteilchens  $x_B / \\pi$")
ax2[0].set_ylabel("γ / g")
ax2[0].set_title("(a) γ hängt davon ab, wo das Bad sitzt", pad=18)
ax2[0].legend(frameon=False, fontsize=8.5, loc="lower center")

# (b) Verstimmung
for b, c in zip(BOX_WIDTHS, cols):
    ax2[1].plot(xs, detune_scan[b], color=c, lw=2, label="b = %.1f" % b)
ax2[1].axhline(0, color=GRAY, lw=0.8)
mark_sites(ax2[1])
ax2[1].set_xlabel("Position des Badteilchens  $x_B / \\pi$")
ax2[1].set_ylabel("$(U_{11}-U_{22})$ / g")
ax2[1].set_title("(b) Verstimmung zwischen den Plätzen", pad=18)
ax2[1].legend(frameon=False, fontsize=8.5, loc="lower left")

# (c) γ vs g für drei Positionen, aktuelles g markiert
for name, xb, c in [("Bad auf Barriere", 0.0, BLUE),
                    ("Bad bei x = π/4", np.pi / 4, AQUA),
                    ("Bad auf Platz 1", np.pi / 2, ORANGE)]:
    slope = overlap(F12, R_at(B_REF, xb)).real
    ax2[2].plot(G_SCAN, G_SCAN * slope, color=c, lw=2, label=name)
    ax2[2].plot(G, G * slope, "o", color=c, ms=7)
ax2[2].axvline(G, color=GRAY, lw=0.8, ls="--")
ax2[2].text(G, 1.0, " aktuelles g = %.2f" % G, transform=ax2[2].get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8, color=GRAY)
ax2[2].axhline(0, color=GRAY, lw=0.8)
ax2[2].set_xlabel("Kopplung g  (g > 0: repulsiv)")
ax2[2].set_ylabel("γ")
ax2[2].set_title("(c) γ vs. g  (b = %.1f)" % B_REF, pad=18)
ax2[2].legend(frameon=False, fontsize=9)

fig2.tight_layout()
fig2.savefig("gamma_scan_kspace.png", dpi=150)
print("\nPlot gespeichert: gamma_scan_kspace.png")
#%%
# ---------------------------------------------------------------------------
# 18) EINE BESTIMMTE KASTENPOSITION ANSCHAUEN
# ---------------------------------------------------------------------------
X_B_SHOW = np.pi / 4        # <- hier die Position des Kastens wählen
B_SHOW   = B_REF            # <- und die Breite

# γ und Verstimmung (Impulsraum, wie oben)
gpg = overlap(F12, R_at(B_SHOW, X_B_SHOW)).real
dpg = overlap(F11 - F22, R_at(B_SHOW, X_B_SHOW)).real
print("\nKasten bei x_B = %.3f π, Breite b = %.2f, g = %.2f:" % (X_B_SHOW/np.pi, B_SHOW, G))
print("  γ = %.6f   U11−U22 = %.6f   γ/J = %.4f" % (G*gpg, G*dpg, G*gpg/J_fourier))

# Baddichte auf dem Ortsgitter, nur zum Anschauen
B_show   = box_ground_state(B_SHOW) * np.exp(-1j * q_l * X_B_SHOW)
phi_show = np.exp(1j * np.outer(x, q_l)) @ B_show / np.sqrt(L_RING)

fig3, ax3 = plt.subplots(figsize=(7, 4))
ax3.plot(x/np.pi, np.abs(w1)**2, color=BLUE, lw=2, label="$|w_1|^2$ (Platz 1)")
ax3.plot(x/np.pi, np.abs(w2)**2, color=AQUA, lw=2, label="$|w_2|^2$ (Platz 2)")
ax3.plot(x/np.pi, np.abs(phi_show)**2, color=ORANGE, lw=2, label="$|\\varphi_B|^2$ (Bad im Kasten)")
ax3.axvspan((X_B_SHOW - B_SHOW/2)/np.pi, (X_B_SHOW + B_SHOW/2)/np.pi,
            color=ORANGE, alpha=0.12, lw=0, label="Kasten")
ax3.set(xlabel="x / π", ylabel="Dichte",
        title="Kasten bei $x_B$ = %.2f π:  γ = %.5f" % (X_B_SHOW/np.pi, G*gpg))
ax3.legend(frameon=False, fontsize=9)
fig3.tight_layout()
#%%
# ---------------------------------------------------------------------------
# 19) ZWEI KÄSTEN: JE EINER AUF PLATZ 1 UND PLATZ 2
# ---------------------------------------------------------------------------
# Zwei Varianten:
#
#  (A) EIN Badteilchen im Potential mit zwei Kästen.
#      Grundzustand = symmetrische Überlagerung  φ_B = (φ_Kasten1 + φ_Kasten2)/√2
#      -> Baddichte je zur Hälfte in beiden Kästen.
#      (Nicht per eigh: die Kästen sind so gut getrennt, dass Grund- und
#       1. angeregter Zustand numerisch entartet sind und eigh eine beliebige
#       Mischung liefern könnte. Darum die Überlagerung explizit bauen.)
#      H_SB = (γ* a1†a2 + h.c.) b†b + U11 a1†a1 b†b + U22 a2†a2 b†b
#
#  (B) ZWEI Badmoden: b1 im Kasten bei Platz 1, b2 im Kasten bei Platz 2.
#      H_SB = Σ_m [ (γ_m* a1†a2 + h.c.) + U11^(m) a1†a1 + U22^(m) a2†a2 ] b_m† b_m
#      Mit je einem Teilchen pro Kasten (n_b1 = n_b2 = 1) addieren sich die Beiträge.

X_BOX1, X_BOX2 = R_sites[0], R_sites[1]     # Kästen auf Platz 1 (π/2) und Platz 2 (3π/2)
B_TWO = B_REF                                # Kastenbreite

B0   = box_ground_state(B_TWO)               # Kasten bei x = 0 ...
B_k1 = B0 * np.exp(-1j * q_l * X_BOX1)       # ... verschoben auf Platz 1
B_k2 = B0 * np.exp(-1j * q_l * X_BOX2)       # ... verschoben auf Platz 2

def couplings(B):
    """γ/g, U11/g, U22/g für Bad-Koeffizienten B(l) — rein im Impulsraum."""
    R = np.correlate(B, B, mode="full")
    return (overlap(F12, R).real, overlap(F11, R).real, overlap(F22, R).real)

# (A) ein Teilchen, symmetrisch über beide Kästen
B_sym = (B_k1 + B_k2) / np.linalg.norm(B_k1 + B_k2)
gA, U11A, U22A = couplings(B_sym)

# (B) zwei Moden, je eine pro Kasten
g1, U11_1, U22_1 = couplings(B_k1)          # Mode b1 (Platz 1)
g2, U11_2, U22_2 = couplings(B_k2)          # Mode b2 (Platz 2)

print("\n=== Zwei Kästen auf den Plätzen (b = %.1f, g = %.2f) ===" % (B_TWO, G))
print("(A) ein Badteilchen über beide Kästen verteilt:")
print("    γ = %.6f   U11 = %.6f   U22 = %.6f   U11−U22 = %.1e   γ/J = %.4f"
      % (G*gA, G*U11A, G*U22A, G*(U11A-U22A), G*gA/J_fourier))
print("(B) zwei Badmoden, je eine pro Kasten:")
print("    Mode b1 (Platz 1): γ1 = %.6f   U11 = %.6f   U22 = %.6f" % (G*g1, G*U11_1, G*U22_1))
print("    Mode b2 (Platz 2): γ2 = %.6f   U11 = %.6f   U22 = %.6f" % (G*g2, G*U11_2, G*U22_2))
print("    beide besetzt   : γ1+γ2 = %.6f   Verstimmung = %.1e   (γ1+γ2)/J = %.4f"
      % (G*(g1+g2), G*((U11_1+U11_2)-(U22_1+U22_2)), G*(g1+g2)/J_fourier))
print("    nur b1 besetzt  : γ1 = %.6f   Verstimmung U11−U22 = %.6f"
      % (G*g1, G*(U11_1-U22_1)))

# Bild: wo die Kästen sitzen
phi_k1 = np.exp(1j * np.outer(x, q_l)) @ B_k1 / np.sqrt(L_RING)
phi_k2 = np.exp(1j * np.outer(x, q_l)) @ B_k2 / np.sqrt(L_RING)
fig4, ax4 = plt.subplots(figsize=(7, 4))
ax4.plot(x/np.pi, np.abs(w1)**2, color=BLUE, lw=2, label="$|w_1|^2$ (Platz 1)")
ax4.plot(x/np.pi, np.abs(w2)**2, color=AQUA, lw=2, label="$|w_2|^2$ (Platz 2)")
ax4.plot(x/np.pi, np.abs(phi_k1)**2, color=ORANGE, lw=2, label="Bad in Kasten 1 bzw. 2")
ax4.plot(x/np.pi, np.abs(phi_k2)**2, color=ORANGE, lw=2)
for xb in (X_BOX1, X_BOX2):
    ax4.axvspan((xb - B_TWO/2)/np.pi, (xb + B_TWO/2)/np.pi, color=ORANGE, alpha=0.12, lw=0)
ax4.set(xlabel="x / π", ylabel="Dichte", title="Zwei Kästen auf den Plätzen")
ax4.legend(frameon=False, fontsize=9)
fig4.tight_layout()
# %%